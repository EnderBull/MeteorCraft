import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import Image, ImageCms

from meteor_align.panorama_encoding import _convert_rgb, encode_panorama


class ImagecodecsRuntimeTests(unittest.TestCase):
    def test_cold_start_and_mask_lookup_with_missing_package(self):
        subprocess.run([sys.executable, "-c", dedent("""
            import sys
            from unittest.mock import Mock
            sys.modules["imagecodecs"] = None
            from meteorcraft_ui.sky_mask_controller import SkyMasks

            masks = Mock(worker=None)
            masks.session.project = None
            SkyMasks.refresh(masks)
            masks.status.assert_called_once_with("")
            assert "meteor_align.target_sky" not in sys.modules

            from meteor_align import target_sky
            assert "meteor_align.desktop_stitch" not in sys.modules
            from meteor_align import desktop_stitch, meteor_viewport
        """)], check=True)

    def test_missing_codec_allows_png_and_reports_tiff_failure(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.tif"
            pixels = np.zeros((4, 6, 4), dtype=np.uint16)
            profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
            tifffile.imwrite(source, pixels, photometric="rgb", extrasamples="unassalpha", iccprofile=profile)
            with patch.dict(sys.modules, imagecodecs=None):
                encode_panorama(source, root / "result.png", {"format": "png", "bits": 8})
                with Image.open(root / "result.png") as output:
                    self.assertEqual(output.size, (6, 4))
                with self.assertRaisesRegex(ValueError, "imagecodecs.*重新启动"):
                    encode_panorama(source, root / "result.tif", {"format": "tiff"})
            self.assertFalse((root / "result.tif").exists())

    def test_missing_native_color_extension_reports_repair_action(self):
        codecs = SimpleNamespace(CMS=SimpleNamespace(available=False))
        with patch.dict(sys.modules, imagecodecs=codecs):
            with self.assertRaisesRegex(ValueError, "imagecodecs.*修复安装"):
                _convert_rgb(np.zeros((1, 1, 3), np.uint16), b"source", b"target")

    def test_missing_lzw_decoder_reports_error_for_adopted_sky_image(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "adopted.tif"
            tifffile.imwrite(source, np.zeros((4, 6, 3), np.uint16), photometric="rgb", compression="lzw")
            subprocess.run([sys.executable, "-c", dedent("""
                import sys
                import unittest
                sys.modules["imagecodecs"] = None
                from meteor_align.auto_target_sky import generate
                from meteor_align.project import signature
                path = sys.argv[1]
                record = dict(image=path, size=[6, 4], image_signature=signature(path))
                with unittest.TestCase().assertRaisesRegex(ValueError, "imagecodecs.*重新启动"):
                    generate(record, lambda: False)
            """), str(source)], check=True)
