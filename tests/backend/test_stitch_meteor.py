"""Regression coverage for the stitched-reference camera and its held-out star checks."""
import unittest

import numpy as np

from meteor_align.stitch_meteor import chart_pixels, chart_rays, forward, manual_fit


class StitchMeteorTest(unittest.TestCase):
    def test_supported_projections_round_trip_with_off_center_crop(self):
        points = np.array([[14., 48.], [311.25, 170.5], [155., 225.]])
        for kind in (0, 1, 2, 4, 5, 6):
            chart = dict(kind=kind, center=[143.5,119.5], scale=250, size=[400,300])
            with self.subTest(projection=kind):
                self.assertTrue(np.isfinite(chart_rays(points, chart)).all())
                np.testing.assert_allclose(chart_pixels(chart_rays(points, chart), chart), points)

    def test_manual_samples_use_same_camera_and_holdout(self):
        size = [880,640]
        chart = dict(kind=4, center=[380,355], scale=240, size=[800,800])
        points = np.array([[110,160],[170,120],[350,120],[410,410],[520,270],
                           [640,210],[240,500],[400,460],[680,500],[420,130],[590,390],[580,180]])
        camera = dict(size=size,kind="rectilinear",focal=390,params=[0]*8,orientation=np.eye(3).tolist())
        target = forward(points,dict(camera=camera,chart=chart))
        model, metrics = manual_fit(points,target,size,chart)
        self.assertEqual(metrics["holdout_stars"],3)
        self.assertLess(metrics["holdout_p95_px"],.01)
        np.testing.assert_allclose(forward(points,model), target, atol=.01)
        with self.assertRaisesRegex(ValueError,"至少 8 对"):
            manual_fit(points[:6],target[:6],size,chart)
        target[0] += 30
        with self.assertRaisesRegex(ValueError,"留出星"):
            manual_fit(points,target,size,chart)
