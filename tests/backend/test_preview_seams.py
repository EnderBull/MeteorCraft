"""Regression checks for ownership captured from one desktop preview."""
from pathlib import Path
from io import BytesIO
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import tifffile

from meteor_align.preview_seams import PreviewSeams, _owners


class PreviewOwnershipTests(TestCase):
    def test_periodic_halo_uses_original_columns_on_both_sides(self):
        from meteor_align import desktop_stitch as stitch, viewport_renderer as renderer

        # A nonzero crop origin, odd width and a halo spanning more than one turn.
        crop = (3, 10, 2, 5)
        expected = (np.arange(-6, 19) - 3) % 7 + 3
        selected = np.tile(expected, (3, 1))

        def load(native, layout, profile, layers, owners, x, y, cancelled, memory):
            left, right, top, bottom = layout.crop
            self.assertTrue(3 <= left < right <= 10)
            np.testing.assert_array_equal(owners[0], np.arange(left, right))
            rgba = np.zeros((bottom-top, right-left, 4), np.uint16)
            rgba[..., 0] = np.arange(left, right)
            layers[0] = left, top, rgba

        with TemporaryDirectory() as tmp, patch.object(renderer, "_load_layers", side_effect=load):
            folder = Path(tmp)
            native = stitch._Native(folder, lambda: False)
            full = stitch._Layout(folder/"full.pto", crop, None, None, True)
            layers = renderer._periodic_layers(native, full, b"p w7 h5 S3,10,2,5\n", None,
                                              -6, 19, 2, 5, selected, 2, lambda: False, 1024)
            x, y, rgba = layers[0]
            self.assertEqual((x, y), (-6, 2))
            np.testing.assert_array_equal(rgba[..., 0], selected)
            self.assertEqual(layers[1][2].size, 0)

    def test_rotation_preserves_discrete_owners_and_transparent_pixels(self):
        composition = (b'p f4 w5 h5 v180\ni w5 h5\n# meteorcraft-render '
                       b'{"bounds":[[0,0],[4,4]],"layers":[[5,5]],"wrap":false}\n')
        with TemporaryDirectory() as folder:
            source = Path(folder) / 'source'
            source.touch()
            base = PreviewSeams([source])
            base.owners = np.full((5,5), -1, np.int32)
            base.owners[2, 3:5] = 0
            base.bind(composition)
            rgba = np.full((5,5,4), 65535, np.uint16)
            rgba[4,2,3] = 0
            data = BytesIO()
            tifffile.imwrite(data, rgba, photometric="rgb")
            result = base.rotated(composition, data.getvalue(), 90., 1.)
            self.assertEqual(result.owners[3,2], 0)
            self.assertEqual(np.count_nonzero(result.owners == 0), 1)

    def test_saved_ownership_requires_exact_geometry_preview_and_originals(self):
        composition = (b'p f0 w8 h6 v60\ni w8 h6\n# meteorcraft-render '
                       b'{"bounds":[[0,0],[7,5]],"layers":[[8,6]],"wrap":false}\n')
        with TemporaryDirectory() as folder, patch('meteor_align.analysis_cache.get', return_value=None):
            source = Path(folder) / 'original.tif'
            source.write_bytes(b'original')
            paths = [source]
            seams = PreviewSeams(paths)
            seams.owners = np.zeros((6, 8), np.int32)
            seams.bind(composition)
            archive = seams.serialize(composition, b'preview')
            restored = PreviewSeams.restore(paths, composition, b'preview', archive)
            self.assertTrue(restored.from_project)
            np.testing.assert_array_equal(restored.owners, seams.owners)
            self.assertIsNone(PreviewSeams.restore(paths, composition, b'changed', archive))
            self.assertIsNone(PreviewSeams.restore(paths, composition + b'\n', b'preview', archive))
            self.assertIsNone(PreviewSeams.restore(paths, composition, b'preview', archive[:30]))
            with patch('meteor_align.analysis_cache.get', side_effect=[None, seams.owners]):
                migrated = PreviewSeams.restore(paths, composition, b'preview', archive[:30])
                self.assertFalse(migrated.from_project)
                np.testing.assert_array_equal(migrated.owners, seams.owners)
            source.write_bytes(b'different original')
            self.assertIsNone(PreviewSeams.restore(paths, composition, b'preview', archive))

    def test_masks_are_relative_to_output_and_mapped_by_log_order(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            layers = [folder / f'layer-{i:04d}.tif' for i in range(3)]
            for path in layers:
                tifffile.imwrite(path, np.full((6, 8, 4), 65535, np.uint16), photometric='rgb')
            mask = np.zeros((4, 6), np.uint8)
            mask[:, 2:] = 255
            tifffile.imwrite(folder / 'loupe-1.tif', mask, resolution=(1, 1), extratags=[
                (286, '2I', 1, (3, 1), False), (287, '2I', 1, (1, 1), False)])
            (folder / 'blend.log').write_text(
                'loading first image: layer-0000.tif\nloading next image: layer-0001.tif\n'
                'images are redundant\nloading next image: layer-0002.tif\nsaving mask "loupe-1.tif"')
            owners, count = _owners(SimpleNamespace(folder=folder, cancelled=lambda: False),
                                    layers, [(70, 91, 8, 6), (70, 91, 8, 6), (72, 91, 8, 6)],
                                    (12, 8, 70, 91))
            self.assertEqual(count, 1)
            self.assertEqual(tuple(owners[1, 4:6]), (0, 2))
            self.assertEqual(tuple(owners[0, 7:9]), (0, 2))
            self.assertEqual(owners[6, 0], -1)
