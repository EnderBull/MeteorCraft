"""Verify read-only, bounded original-TIFF matching through public entry points."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np
import tifffile

from meteor_align import desktop_stitch, panorama_matches, tiff_luminance
from meteor_align.panorama_control_geometry import ControlGeometry
from meteor_align.tiff_luminance import LuminanceReader


class DirectTiffAlignmentTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.rng = np.random.default_rng(813)

    def write(self, name, pixels, **options):
        path = self.folder / name
        tifffile.imwrite(path, pixels, photometric='rgb', **options)
        return path

    def test_reduced_reader_handles_single_strip_compressed_strips_and_edge_tiles(self):
        pixels = self.rng.integers(0, 65536, (601, 917, 3), dtype=np.uint16)
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        reduced = cv2.resize(gray, (417, 273), interpolation=cv2.INTER_AREA)
        low, high = np.percentile(reduced, [1, 99.8])
        gain = 240 / (high - low)
        expected = cv2.convertScaleAbs(reduced, alpha=gain, beta=-low * gain)
        options = [
            dict(rowsperstrip=601, byteorder='>'),
            dict(rowsperstrip=17, compression='deflate', predictor=True),
            dict(tile=(32, 64), compression='deflate'),
            dict(tile=(608, 64), compression='deflate'),
        ]
        paths = [self.write(f'source-{i}.tif', pixels, **opt) for i, opt in enumerate(options)]

        def snapshot():
            return {p.name: (sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
                    for p in self.folder.iterdir()}

        before = snapshot()
        times = {}
        reader = LuminanceReader(paths, proxy_edge=417, timings=times)
        with patch.object(tifffile.TiffPage, 'asarray', side_effect=AssertionError('whole page decode')):
            with ThreadPoolExecutor(max_workers=4) as pool:
                proxies = list(pool.map(reader.get_proxy, [*range(len(paths)), 0]))
            self.assertIs(proxies[0], proxies[-1])
            for i, proxy in enumerate(proxies[:-1]):
                self.assertEqual(reader.source_size(i), (917, 601))
                self.assertEqual(proxy.dtype, np.uint8)
                np.testing.assert_allclose(proxy, expected, rtol=0, atol=1)
            self.assertEqual(times['proxy_reads'], len(paths))
            self.assertEqual(times['full_reads'], 0)
            self.assertEqual(times['proxy_bytes'], len(paths) * expected.nbytes)
            self.assertEqual(reader.bytes, 0)
            for i in range(len(paths)):
                np.testing.assert_array_equal(reader.get_full_raw(i), gray)
        self.assertEqual(snapshot(), before)

    def test_oversized_codec_segments_decode_exclusively_while_raw_bands_proceed(self):
        pixels = self.rng.integers(0, 65536, (64, 64, 3), dtype=np.uint16)
        paths = [self.write('strip.tif', pixels, compression='deflate', rowsperstrip=64),
                 self.write('tile.tif', pixels, compression='deflate', tile=(64, 64)),
                 self.write('raw.tif', pixels)]
        reader = LuminanceReader(paths)
        entered, both_requested, release = Event(), Event(), Event()
        decoding = []
        wait_for = reader._codec_condition.wait_for
        decode = tiff_luminance._proxy_plane

        def wait_for_budget(predicate):
            if not predicate():
                both_requested.set()
            return wait_for(predicate)

        def hold_codec(page, edge):
            if page.compression != 1:
                decoding.append(page)
                entered.set()
                self.assertTrue(release.wait(5))
            return decode(page, edge)

        with patch.object(tiff_luminance, '_PROXY_CODEC_BUDGET', 4096), \
             patch.object(tiff_luminance, '_proxy_plane', side_effect=hold_codec), \
             patch.object(reader._codec_condition, 'wait_for', side_effect=wait_for_budget), \
             ThreadPoolExecutor(max_workers=3) as pool:
            strip = pool.submit(reader.get_proxy, 0)
            try:
                self.assertTrue(entered.wait(5))
                tile = pool.submit(reader.get_proxy, 1)
                self.assertTrue(both_requested.wait(5))
                raw = pool.submit(reader.get_proxy, 2).result(timeout=5)
                self.assertEqual(len(decoding), 1)
            finally:
                release.set()
            np.testing.assert_array_equal(strip.result(), raw)
            np.testing.assert_array_equal(tile.result(), raw)

    def test_full_planes_use_a_byte_bounded_lru(self):
        pixels = self.rng.integers(0, 65536, (64, 96, 3), dtype=np.uint16)
        paths = [self.write(f'{i}.tif', pixels) for i in range(3)]
        budget = 2 * pixels[..., 0].nbytes
        times = {}
        reader = LuminanceReader(paths, max_bytes=budget, timings=times)
        a, b = reader.get_full_raw(0), reader.get_full_raw(1)
        self.assertIs(reader.get_full_raw(0), a)
        reader.get_full_raw(2)
        self.assertIs(reader.get_full_raw(0), a)
        self.assertIsNot(reader.get_full_raw(1), b)
        self.assertEqual(times['full_reads'], 4)
        self.assertEqual(reader.get_proxy(1).dtype, np.uint8)
        self.assertEqual(times['proxy_reads'], 0)
        self.assertEqual(times['full_reads'], 4)
        self.assertLessEqual(reader.bytes, budget)
        self.assertEqual(times['full_cache_peak_bytes'], budget)

        limited = LuminanceReader(paths, max_bytes=a.nbytes - 1)
        self.assertIsNot(limited.get_full_raw(0), limited.get_full_raw(0))
        self.assertEqual(limited.bytes, 0)

    def test_refinement_groups_shared_frames_and_recovers_sub_8bit_texture(self):
        # All pixels have exactly the same upper byte; correlating a truncated
        # image cannot recover the deliberately biased seed locations.
        native = 40960 + self.rng.integers(0, 100, (242, 256), dtype=np.uint16)
        self.assertEqual(np.ptp(native >> 8), 0)
        rgb = np.repeat(native[..., None], 3, axis=2)
        paths = [self.write(f'frame-{i}.tif', rgb) for i in range(5)]
        points = np.array([(x, y, x + 1., y - 2.) for x in (61, 125, 192) for y in (60, 120, 180)])
        pairs = [(0, 1), (2, 3), (0, 4), (0, 2)]
        reader = LuminanceReader(paths, max_bytes=2 * native.nbytes, timings={})
        rows = panorama_matches._refine(dict.fromkeys(pairs, points), reader, lambda: None, lambda _: None)
        results = panorama_matches.control_groups(rows)
        self.assertEqual(set(results), set(pairs))
        for coords in results.values():
            coords = np.asarray(coords)
            self.assertEqual(len(coords), len(points))
            np.testing.assert_allclose(coords[:, :2], coords[:, 2:], atol=.1)
        self.assertEqual(reader.timings['full_reads'], 6)
        self.assertEqual(reader.timings['proxy_reads'], 0)
        self.assertEqual(reader.bytes, 2 * native.nbytes)

    def test_prepare_matches_times_real_pair_matching_without_working_images(self):
        height, width = 384, 512
        pixels = self.rng.integers(0, 65536, (height, width, 3), dtype=np.uint16)
        pixels = cv2.GaussianBlur(pixels, (0, 0), 1.2)
        paths = [self.write('a.tif', pixels), self.write('b.tif', np.roll(pixels, 8, axis=1))]
        project = self.folder / 'pair.pto'
        rows = [f'i w{width} h{height} f0 v65 n"{p.name}"' for p in paths]
        project.write_text('\n'.join(rows) + '\n', encoding='utf8')
        masks = [np.zeros((12, 16), np.float32) for _ in paths]
        geometry = ControlGeometry(np.array([[width, height]] * 2), [65.] * 2, [None] * 2,
                                   masks, np.ones(2))
        timings = {}
        started = perf_counter()
        with patch.object(panorama_matches, 'load_control_geometry', return_value=geometry), \
             patch.object(panorama_matches, '_overlap_samples', side_effect=ValueError):
            result = panorama_matches.prepare_matches(
                Mock(folder=self.folder), paths, project, lambda _: None,
                desktop_stitch._validate_alignment, lambda: None, timings=timings)
        elapsed = perf_counter() - started
        points = np.asarray(result.raw[0, 1])
        self.assertGreaterEqual(len(points), 8)
        np.testing.assert_allclose(np.median(points[:, 2:] - points[:, :2], axis=0), [8, 0], atol=.5)
        self.assertEqual(timings['proxy_reads'], 2)
        self.assertEqual(timings['full_reads'], 2)
        self.assertGreater(timings['read_and_luminance_s'], 0)
        self.assertGreater(timings['pair_matching_s'], 0)
        self.assertLessEqual(timings['read_and_luminance_s'] + timings['pair_matching_s'], elapsed)
        self.assertEqual(timings['color_conversion_s'], 0)
        self.assertEqual(set(self.folder.iterdir()), {*paths, project})

    def test_timing_is_optional_for_existing_callers(self):
        for entry in (panorama_matches.prepare_matches, desktop_stitch.render_preview):
            params = signature(entry)
            self.assertIsNone(params.parameters['timings'].default)
            params.bind(*[None] * 6)
