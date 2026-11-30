"""Sky-only color selection in a verified relative panorama."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from scipy.spatial.transform import Rotation
import tifffile

from meteor_align.display_color import LINEAR_METADATA
from meteor_align.photometric_pipeline import prepare
from meteor_align.project import signature
from meteor_align.relative_panorama import frame_id


class RelativeSourceColorTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory(dir=os.environ.get("METEORCRAFT_TEST_CACHE_ROOT"))
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.regions = self.root / "regions"
        self.regions.mkdir()

    def fixture(self, *, offset=350, highlight=False):
        sources = []
        for index, identifier in enumerate(("reference", "other")):
            path = self.root / f"{identifier}.tif"
            pixels = np.full((640, 800, 3), 4200 - index * offset, np.uint16)
            if highlight and index:
                pixels[176:208, 288:328] = 64500
            tifffile.imwrite(path, pixels, photometric="rgb", metadata=LINEAR_METADATA)
            probability = np.ones((320, 320), np.float32)
            np.save(self.regions / f"{identifier}-prob.npy", probability)
            sources.append(dict(id=identifier, path=str(path), content_role="sky"))
        signatures = {i["id"]: signature(i["path"]) for i in sources}
        poses = dict(reference=np.eye(3).tolist(),
                     other=Rotation.from_euler("y", 8, degrees=True).as_matrix().tolist())
        frame = frame_id("reference", signatures["reference"])
        self.geometry = dict(anchor_id="reference", anchor_signature=signatures["reference"],
                             coordinate_frame=frame, source_size=[800, 640], intrinsics=[288, 399.5, 319.5],
                             sky_poses=poses, poses={}, reference_pose=poses["reference"])
        self.project = dict(schema_version=1, sources=sources, panorama=dict(mode="surround"))

    def test_highlight_rejects_brightening_and_falls_back(self):
        self.fixture(highlight=True)
        result = prepare(self.project, self.regions, lambda _: None, relative_geometry=self.geometry)
        self.assertFalse(result["sources"])
        self.assertEqual(result["groups"][0]["selection"]["selected"], "original")
        exposure = next(candidate for candidate in result["groups"][0]["selection"]["candidates"]
                        if candidate["name"] == "exposure")
        self.assertTrue(any(source["high_clipped"] > 0 for source in exposure["native_guard"]))

    def test_equal_sources_keep_original_with_selection_id(self):
        self.fixture(offset=0)
        result = prepare(self.project, self.regions, lambda _: None, relative_geometry=self.geometry)
        self.assertFalse(result["sources"])
        self.assertTrue(result["selection_id"])
