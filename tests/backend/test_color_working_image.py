import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import imagecodecs
import numpy as np
from PIL import Image, ImageCms
import tifffile

from meteor_align.final_export import image_info
from meteor_align.working_image import create_srgb_working_copy


class ColorWorkingCopyTest(unittest.TestCase):
    def test_transform_preserves_dim_steps_and_records_clipping(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'adobe.tif'
            copy = Path(directory) / 'srgb.tif'
            pixels = np.array([[[10000, 10000, 10000], [10001, 10001, 10001],
                                [0, 65535, 0], [32000, 15000, 7000]]], dtype=np.uint16)
            adobe = imagecodecs.cms_profile('adobergb')
            tifffile.imwrite(source, pixels, photometric='rgb', iccprofile=adobe,
                             extratags=[(271, 's', 0, 'SONY', False),
                                        (272, 's', 0, 'ILCE-7C', False),
                                        (274, 'H', 1, 1, False)])
            # The synthetic fixture uses the LittleCMS compatible variant of
            # the Adobe RGB curve and primaries. The product checks the genuine
            # original profile name; the fixture supplies no commercial ICC asset.
            with patch.object(ImageCms, 'getProfileDescription', return_value='Adobe RGB (1998)'):
                record = create_srgb_working_copy(source, copy)
            self.assertEqual(image_info(copy), ([4, 1], 'srgb'))
            self.assertEqual(record['source_sha256'], hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertEqual(record['source_icc_sha256'], hashlib.sha256(adobe).hexdigest())
            with tifffile.TiffFile(copy) as tif:
                page = tif.pages[0]
                output = page.asarray()
                self.assertEqual(json.loads(page.description), record)
                target = page.tags[34675].value
                self.assertEqual(record['target_icc_sha256'], hashlib.sha256(target).hexdigest())
            reference = imagecodecs.cms_transform(
                pixels, adobe, target, colorspace='RGB', outcolorspace='RGB', outdtype='uint16',
                intent=imagecodecs.CMS.INTENT.RELATIVE_COLORIMETRIC, flags=imagecodecs.CMS.FLAGS.NOOPTIMIZE)
            self.assertLessEqual(int(np.abs(output.astype(np.int32) - reference).max()), 1)
            self.assertEqual(output.dtype, np.uint16)
            self.assertEqual(int(output[0, 1, 1]) - int(output[0, 0, 1]), 1)
            self.assertFalse(np.array_equal(pixels, output))
            self.assertGreaterEqual(record['clipped_pixels'], 1)
            self.assertEqual(record['clipped_channels'],
                             sum(record['clipped_below_rgb']) + sum(record['clipped_above_rgb']))
            self.assertGreater(record['clipped_below_rgb'][0], 0)
            with Image.open(copy) as image:
                exif = image.getexif()
                self.assertEqual((exif[271], exif[272], exif[274]), ('SONY', 'ILCE-7C', 1))
                self.assertEqual(exif.get_ifd(34665)[40961], 1)
            with self.assertRaises(FileExistsError):
                create_srgb_working_copy(source, copy)
            with self.assertRaisesRegex(ValueError, '已是颜色工作副本'):
                create_srgb_working_copy(copy, copy.with_name('duplicate.tif'))

    def test_missing_icc_creates_no_destination(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'untagged.tif'
            copy = Path(directory) / 'srgb.tif'
            tifffile.imwrite(source, np.zeros((3, 4, 3), np.uint16), photometric='rgb')
            with self.assertRaisesRegex(ValueError, '嵌入 ICC'):
                create_srgb_working_copy(source, copy)
            self.assertFalse(copy.exists())
