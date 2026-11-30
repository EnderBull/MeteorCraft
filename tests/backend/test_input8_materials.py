"""TIFF normalization and independent base/meteor participation."""

import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import ImageCms
import tifffile

from meteor_align.core import prepare_region
from meteor_align.final_export import image_info
from meteor_align.image_input import read_image
from meteor_align.material_usage import remove_from_purpose, snapshot


class InputAndMaterialTests(unittest.TestCase):
    def test_equivalent_tiffs_preserve_original(self):
        data = np.tile(np.arange(256, dtype=np.uint8)[None, :, None], (256, 1, 3))
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        with tempfile.TemporaryDirectory() as directory:
            p8, p16 = (Path(directory) / f"{depth}.tif" for depth in (8, 16))
            for path, image in ((p8, data), (p16, data.astype("uint16") * 257)):
                tifffile.imwrite(path, image, photometric="rgb", metadata=None,
                                 extratags=[(34675, "B", len(icc), icc, False)])
            before = hashlib.sha256(p8.read_bytes()).hexdigest()
            self.assertTrue(np.array_equal(read_image(p8), read_image(p16)))
            self.assertEqual(image_info(p8), image_info(p16))
            selection = [[(20, 20), (220, 20), (220, 220), (20, 220)]]
            for left, right in zip(prepare_region(p8, np.eye(3), selection, 12),
                                   prepare_region(p16, np.eye(3), selection, 12)):
                self.assertTrue(np.array_equal(left, right))
            self.assertEqual(hashlib.sha256(p8.read_bytes()).hexdigest(), before)

    def test_shared_material_retains_base_participation(self):
        shared = dict(id="shared", usage="both", enabled=True, base_enabled=True,
                      meteor_enabled=False, polygons=[[[0, 0], [2, 0], [0, 2]]])
        project = dict(sources=[shared])
        self.assertFalse(snapshot(project, "meteor")["sources"][0]["enabled"])
        self.assertTrue(snapshot(project, "base")["sources"][0]["enabled"])
        remove_from_purpose(project, ["shared"], "meteor")
        self.assertEqual(project["sources"], [dict(shared, usage="base")])
        self.assertTrue(shared["base_enabled"])
        self.assertFalse(snapshot(project, "meteor")["sources"])


if __name__ == "__main__":
    unittest.main()
