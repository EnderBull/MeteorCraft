"""Preserve distinct calibration and rendering masks for recovered sky regions."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import ImageCms

import test_preparation_session


class RestrictedSkyPreparationTests(TestCase):
    setUp = test_preparation_session.PreparationSessionTest.setUp
    _model = test_preparation_session.PreparationSessionTest._model
    _open = test_preparation_session.PreparationSessionTest._open

    def _source(self, name, role, pixels):
        path = self.directory / f"{name}.tif"
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        tifffile.imwrite(path, pixels, photometric="rgb", iccprofile=icc)
        return {"id": name, "path": path.name, "usage": "base", "content_role": role,
                "role_confirmed_by": "user"}

    def test_reopened_recovery_uses_strict_sky_for_coverage_and_meteors(self):
        from meteor_align.background_balance import estimate_offsets
        from meteor_align.panorama import make_canvas
        from meteor_align.sky_coverage import frame_coverage
        from meteor_align.sky_region import make_sky_region, calibration_region, rendering_region

        rgb = np.full((40, 60, 3), [10000, 18000, 21000], dtype=np.uint16)
        ridge = rgb.copy()
        ridge[8:23, 41:52] = [60000, 500, 500]
        recovered = self._source("恢复山脊", "sky", ridge)
        empty = self._source("恢复无摄影天空", "sky", ridge)
        plain = self._source("天空", "sky", rgb)
        plain["astrometry"] = self._model(plain, self.directory / "plain.json")

        probability = np.full((320, 320), .02, dtype=np.float32)
        probability[:100, :] = .45
        probability[64:186, 218:278] = .35
        with_sky = probability.copy()
        with_sky[22:58, 51:99] = .98

        def segmentation(path):
            return with_sky if Path(path).name == recovered["path"] else probability

        with patch.object(self.backend.region, "segment_probability", side_effect=segmentation):
            for source in (recovered, empty):
                photo = self.directory / source["path"]
                _, evidence = make_sky_region(photo, allow_recovery=True)
                source.update(sky_edge_exclusion_required=True,
                              astrometry=self._model(source, self.directory / f"{source['id']}-model.json",
                                                     sky_region=evidence))
            self._open(recovered, empty, plain, panorama={"mode": "surround"})
            self.session.save()
            self.session.close()
            self.session.open(self.path)
            reopened, blank, good = self.session.project["sources"]
            building = (105, 247)
            self.assertEqual(calibration_region(reopened)[building], 1)
            self.assertEqual(rendering_region(reopened)[building], 0)
            self.assertFalse(rendering_region(blank).any())
            footprint = frame_coverage(blank)
            self.assertEqual(footprint["status"], "solved")
            self.assertEqual(footprint["boundary_icrs_deg"], [])
            self.assertEqual(make_canvas([blank, good], 300).payload(), make_canvas([good], 300).payload())
            with self.assertRaisesRegex(ValueError, "没有可渲染"):
                make_canvas([blank], 300)
            with patch("meteor_align.background_balance.collect_background_samples",
                       return_value=([np.zeros((1, 3))], [np.ones(1, dtype=bool)], None, 1, {})) as measure:
                offsets, color = estimate_offsets([blank, good], make_canvas([good], 300))
                self.assertEqual(measure.call_args.args[0], [good])
                self.assertEqual(offsets.shape, (2, 3))
                self.assertEqual(color["anchor"], 1)
                self.assertEqual(color["no_sky_coverage_sources"], [blank["id"]])

            meteor = self.session._backend.meteors
            meteor._check_model(reopened, reopened["astrometry"])
            allowed = meteor._sky_mask(reopened, reopened["astrometry"])
            with self.assertRaisesRegex(ValueError, "排除的天空边缘"):
                meteor._check_sky_region(allowed, (60, 40),
                                         [[[43, 13], [48, 13], [48, 18], [43, 18]]],
                                         {"expansion_px": 0})
