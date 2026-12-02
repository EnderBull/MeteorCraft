from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from meteor_align import ha_reference, target_sky
from meteor_align.project import signature


class NativeHaCanvasTests(unittest.TestCase):
    def test_adopted_crop_and_sky_mask_share_native_grid(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            files = root / "workspace" / "files"
            files.mkdir(parents=True)
            # The asymmetric crop exercises rounding of the native canvas origin.
            pto = root / "saved.pto"
            originals = [root / "first.tif", root / "second.tif"]
            for path in originals:
                tifffile.imwrite(path, np.zeros((16, 24, 3), np.uint8), photometric="rgb")
            pto.write_text('p f0 w40 h24 v70 S5,29,3,19\n'
                           + ''.join(f'i f0 n"{p.as_posix()}"\n' for p in originals)
                           + 'c n0 N1 x10 y9 X10 Y9 t0\n'
                           + '# meteorcraft-render {"bounds":[[0,0],[24,16]],"layers":[[24,16],[24,16]],"wrap":false}\n',
                           encoding="utf8")
            preview = root / "preview.tif"
            tifffile.imwrite(preview, np.zeros((16, 24, 3), np.uint8), photometric="rgb")
            record = dict(flavor="desktop_stitch", size=[24, 16], native_size=[61, 41],
                          image=str(preview), image_signature=signature(preview),
                          stitch_geometry={"pto": signature(pto), "sources": [signature(p) for p in originals]})
            def render(paths, composition, size, options, work, destination, progress, cancelled):
                self.assertEqual(list(paths), originals)
                self.assertEqual(composition, pto.read_bytes())
                self.assertEqual(size, (61, 41))
                tifffile.imwrite(destination, np.zeros((41, 61, 3), np.uint16), photometric="rgb")

            with patch.object(ha_reference.desktop_stitch, "render_export", side_effect=render) as output:
                fixed = ha_reference.project_base(record, files)
                self.assertTrue(fixed.is_relative_to(files))
                self.assertEqual(ha_reference.project_base(record, files), fixed)
                output.assert_called_once()
            matte = np.zeros((16, 24), np.uint8)
            matte[:9, 4:15] = 255
            record["_sky_mask"] = target_sky.reviewed_mask(record, target_sky.png_bytes(matte))
            result = tifffile.imread(ha_reference.project_mask(record, fixed))
            expected, _ = target_sky.clip_signal(matte, target_sky.coordinates(pto.read_bytes(), (61, 41)),
                                                 (slice(0, 41), slice(0, 61)), 1., np.ones((1, 1, 1)))
            np.testing.assert_array_equal(result, np.rint(expected*255))
