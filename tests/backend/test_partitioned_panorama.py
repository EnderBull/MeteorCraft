"""Pixel-level tests for the shared seam and bounded multiband windows."""
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from meteor_align.partitioned_panorama import _seams, _window


class PartitionedPanoramaTests(unittest.TestCase):
    def test_detail_seam_miss_never_renders_whole_canvas(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "source.tif"
            source.touch()
            prefix = "meteor_align.partitioned_panorama."
            with patch(prefix + "tool", return_value=source), patch(prefix + "_export_layout"), \
                    patch(prefix + "_parameters", return_value=(4, 3200, 3200, 200.)), \
                    patch(prefix + "analysis_cache.get", return_value=None), patch(prefix + "_remap") as remap:
                with self.assertRaisesRegex(ValueError, "接缝"):
                    _seams(folder, b"current", (6400, 6400), [source], b"", lambda: False, None,
                           cached_only=True)
                remap.assert_not_called()

    def test_black_coarse_mask_retries_same_layers_and_ignores_incomplete_masks(self):
        import tifffile

        with TemporaryDirectory() as tmp:
            parent = Path(tmp)
            layer = parent / "layer-0000.tif"
            rgba = np.full((4, 3200, 4), 65535, np.uint16)
            tifffile.imwrite(layer, rgba, photometric="rgb")
            native = Mock(folder=parent)
            layout = Mock(wrap=False)

            def run(stage, executable, *options):
                self.assertEqual(options[-1], layer.name)
                if stage == "seams":
                    (parent / "mask-1.tif").touch()
                    (parent / "seams.log").write_text("mask is entirely black")
                    raise ValueError("native failure")
                self.assertIn("--fine-mask", options)
                (parent / "seams-fine.log").write_text("loading first image: layer-0000.tif")

            native.run.side_effect = run
            prefix = "meteor_align.partitioned_panorama."
            with patch(prefix + "tool", return_value=layer), patch(prefix + "analysis_cache.get", return_value=None), \
                    patch(prefix + "analysis_cache.put"), patch(prefix + "_export_layout", return_value=layout), \
                    patch(prefix + "_parameters", return_value=(4, 3200, 4, 200.)), \
                    patch(prefix + "_remap", return_value=(native, layout, [layer], [(0, 0, 3200, 4)])), \
                    patch(prefix + "_remap_coverage", return_value=nullcontext(((0, 0),))):
                owners, _ = _seams(parent, b"geometry", (3200, 4), [layer], b"", lambda: False, None)
            self.assertTrue((owners == 0).all())
            self.assertEqual(native.run.call_count, 2)

    def test_shared_seams_bound_to_input_and_composition_across_scales(self):
        with TemporaryDirectory() as tmp:
            parent = Path(tmp)
            source = parent / "source.tif"
            source.write_bytes(b"original")
            owners = np.zeros((16, 3200), np.int32)
            binding = []

            def lookup(kind, path, key):
                if not binding:
                    binding.append(key)
                return owners if key == binding[0] else None

            with patch("meteor_align.partitioned_panorama.analysis_cache.get", side_effect=lookup), \
                    patch("meteor_align.partitioned_panorama.tool", return_value=source), \
                    patch("meteor_align.partitioned_panorama._export_layout"), \
                    patch("meteor_align.partitioned_panorama._parameters", return_value=(4, 3200, 16, 200.)), \
                    patch("meteor_align.partitioned_panorama._remap", side_effect=RuntimeError("rebuild")):
                for size in ((20000, 100), (40000, 200)):
                    result, _ = _seams(parent, b"geometry", size, [source], b"", lambda: False, None)
                    self.assertIs(result, owners)
                with self.assertRaisesRegex(RuntimeError, "rebuild"):
                    _seams(parent, b"changed", size, [source], b"", lambda: False, None)
                source.write_bytes(b"modified input")
                with self.assertRaisesRegex(RuntimeError, "rebuild"):
                    _seams(parent, b"geometry", size, [source], b"", lambda: False, None)

    def test_shared_seams_at_intersecting_window_boundaries(self):
        rng = np.random.default_rng(149)
        colors = rng.integers(1000, 40000, (704, 704, 4), dtype=np.uint16)
        colors[..., 3] = 65535
        second = np.roll(colors, 2, axis=1)
        rows, cols = np.indices(colors.shape[:2])
        owner = (cols > rows).astype(np.int32)
        layers = [(0, 0, colors), (0, 0, second)]
        ref = _window(layers, owner.copy(), 0, 0, (0,), lambda: False)
        for x, y in ((0, 0), (64, 0), (0, 64), (64, 64)):
            tile = _window(layers, owner[y:y+640, x:x+640].copy(), x, y, (0,), lambda: False)
            np.testing.assert_array_equal(ref[328:376, 328:376],
                                          tile[328-y:376-y, 328-x:376-x])

    def test_partial_alpha_and_invalid_owner_fallback(self):
        layer = np.full((64, 96, 4), 50000, np.uint16)
        layer[:, :5, 3] = 0
        owner = np.full((64, 128), -1, np.int32)
        rgba = _window([(8, 0, layer)], owner, 0, 0, (0,), lambda: False)
        np.testing.assert_array_equal(rgba[:, 8:104, 3], layer[..., 3])
        self.assertFalse(rgba[:, :13].any())
        self.assertFalse(rgba[:, 104:].any())
        self.assertGreater(rgba[32, 50, :3].min(), 49990)
