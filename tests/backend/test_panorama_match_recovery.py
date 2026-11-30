"""Control-point recovery must preserve the original PTO and respect cancellation."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
import os

import numpy as np
from PIL import ImageCms
import tifffile

from meteor_align import desktop_stitch, panorama_matches


class MatchingRecoveryTests(TestCase):
    def setUp(self):
        base = Path(os.environ.get("METEOR_CACHE_ROOT", ".cache")) / "match-tests"
        base.mkdir(parents=True, exist_ok=True)
        temporary = TemporaryDirectory(dir=base)
        self.addCleanup(temporary.cleanup)
        self.native = Mock(folder=Path(temporary.name), cancelled=lambda: False)
        self.native.composition_shown = False
        self.native.on_geometry = None
        self.project = self.native.folder / "alignment.pto"
        self.pristine = b'p f2\ni w6000 h4000 f0 v100 n"pristine.tif"\n'

    def test_disconnected_candidate_graph_expands_before_full_fallback(self):
        self.project.write_bytes(self.pristine)
        paths = [Path(f"input-{index}.tif") for index in range(3)]
        with patch.object(panorama_matches, "_proxy_features", return_value=[]), \
             patch.object(panorama_matches, "_candidate_groups", return_value={}) as candidates, \
             patch.object(panorama_matches, "_refine", return_value=[]):
            prepared = panorama_matches.prepare_matches(
                self.native, paths, self.project, Mock(), Mock(side_effect=ValueError), Mock())
        self.assertIsNone(prepared)
        self.assertEqual(self.project.read_bytes(), self.pristine)
        self.assertEqual(candidates.call_count, 2)
        self.assertEqual(candidates.call_args_list[0].args[1], [(0, 1), (0, 2), (1, 2)])
        self.assertTrue(candidates.call_args_list[1].kwargs["supplement"])

    def test_failed_fast_solver_restarts_full_solver_from_pristine_project(self):
        calls = []
        def run(stage, *args, **kwargs):
            calls.append(stage)
            if stage == "initialize":
                self.project.write_bytes(self.pristine)
            elif self.project.read_bytes() != self.pristine:
                raise ValueError("failed fast solve")

        def prepare(*args):
            self.project.write_bytes(b"partial camera solution")
            return panorama_matches.PreparedControls({}, None)

        self.native.run.side_effect = run
        with patch.object(panorama_matches, "prepare_matches", side_effect=prepare), \
             patch.object(desktop_stitch, "_validate_alignment"):
            path, used_fast = desktop_stitch._alignment(self.native, [], None, Mock())
        self.assertEqual(calls, ["initialize", "seed-lines", "solve"])
        self.assertEqual(path.read_bytes(), self.pristine)
        self.assertFalse(used_fast)

    def test_cancelling_does_not_trigger_full_matching(self):
        self.native.run.side_effect = lambda *a, **kw: self.project.write_bytes(self.pristine)
        with patch.object(panorama_matches, "prepare_matches", side_effect=InterruptedError), \
             self.assertRaises(InterruptedError):
            desktop_stitch._alignment(self.native, [], None, Mock())
        self.native.run.assert_called_once()

    def test_failed_photometry_discards_temporary_frame_before_full_matching(self):
        order = []
        self.native.on_composition_frame.side_effect = lambda frame: order.append(frame)

        def run(stage, *args, **kwargs):
            order.append(stage)
            if stage == "initialize":
                self.project.write_bytes(self.pristine)
            if stage == "solve":
                self.assertEqual(self.project.read_bytes(), self.pristine)

        def fail_after_frame(*args):
            self.native.composition_shown = True
            self.project.write_bytes(b"incomplete")
            raise ValueError("photometry failed")

        self.native.run.side_effect = run
        with patch.object(panorama_matches, "prepare_matches"), \
             patch.object(desktop_stitch, "_solve_prepared", side_effect=fail_after_frame), \
             patch.object(desktop_stitch, "_validate_alignment"):
            _, fast = desktop_stitch._alignment(self.native, [], None, Mock())
        self.assertFalse(fast)
        self.assertEqual(order, ["initialize", None, "solve"])
        self.assertFalse(self.native.composition_shown)

    def test_only_the_overlap_probe_uses_spatially_distributed_points(self):
        from itertools import combinations
        from meteor_align.panorama_control_geometry import control_groups, control_rows

        sizes = np.array([(6000, 4000)] * 16)
        coords = [(x, y, x + 1, y + 2) for x in range(0, 5000, 1000) for y in range(0, 3500, 700)]
        groups = {pair: coords for pair in combinations(range(len(sizes)), 2)}
        content = self.pristine + b'\n'.join(control_rows(groups)) + b'\n'
        self.project.write_bytes(content)
        probe = panorama_matches._rough_input(self.project, groups, sizes, lambda: None)
        self.assertNotEqual(probe, self.project)
        limited = control_groups(probe.read_bytes().splitlines())
        self.assertEqual(limited.keys(), groups.keys())
        for points in limited.values():
            self.assertEqual(len(points), 10)
            self.assertTrue(set(map(tuple, points)).issubset(coords))
            np.testing.assert_array_equal(np.ptp(points, axis=0), np.ptp(coords, axis=0))
        self.assertEqual(self.project.read_bytes(), content)
        self.assertEqual(panorama_matches._rough_input(self.project, {(0, 1): coords}, sizes, lambda: None),
                         self.project)

    def test_composition_frame_keeps_offsets_and_transparent_holes(self):
        pixels = np.zeros((2, 2, 4), np.uint16)
        red, green = [65535, 0, 0, 65535], [0, 65535, 0, 65535]
        pixels[0, 0] = red
        pixels[1, 1] = red
        first = self.native.folder / 'first.tif'
        tifffile.imwrite(first, pixels, photometric='rgb', resolution=(1, 1))
        pixels.fill(0)
        pixels[1, 0] = green
        second = self.native.folder / 'second.tif'
        tifffile.imwrite(second, pixels, photometric='rgb', resolution=(1, 1),
                         extratags=[(286, '2I', 1, (1, 1), False)])
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        result = desktop_stitch._composition_frame([first, second], (0, 0), 3, 2, profile, lambda: False)
        expected = np.zeros((2, 3, 4), np.uint8)
        expected[0, 0] = [255, 0, 0, 255]
        expected[1, 1] = [0, 255, 0, 255]
        np.testing.assert_allclose(result, expected, atol=1)

    def test_failed_sparse_probe_retries_full_controls_and_cancel_propagates(self):
        sparse = self.native.folder / "probe.pto"
        sizes = np.array([(6000, 4000), (6000, 4000)])
        groups = {(0, 1): [(0, 0, 0, 0)] * 8}
        restored = np.zeros((2, 1, 25, 2))
        with patch.object(panorama_matches, "_rough_input", return_value=sparse), \
             patch.object(panorama_matches, "_overlap_samples", side_effect=[ValueError(), restored]) as run:
            panorama_matches._weak_pairs(self.native, self.project, 2, groups, sizes, lambda: None)
        self.assertEqual([call.args[1] for call in run.call_args_list], [sparse, self.project])
        with patch.object(panorama_matches, "_rough_input", return_value=sparse), \
             patch.object(panorama_matches, "_overlap_samples", side_effect=InterruptedError) as run, \
             self.assertRaises(InterruptedError):
            panorama_matches._weak_pairs(self.native, self.project, 2, groups, sizes, lambda: None)
        run.assert_called_once()
