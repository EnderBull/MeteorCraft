"""Projection mode validation and surround rotation round-trip."""

import unittest

import numpy as np

from meteor_align.local_framing import FramedCanvas
from meteor_align.local_projection import make_local_canvas
from meteor_align.panorama import StereoCanvas
from meteor_align.panorama_workflow import composition_for_mode


class ProjectionModeTests(unittest.TestCase):
    def test_mode_change_resets_incompatible_state(self):
        cases = [
            ("surround", {}, "surround"),
            ("surround", {"projection": "mercator", "output": "old"}, "mercator"),
            ("local", {"projection": "surround", "output": "old"}, "auto"),
            ("local", {}, "auto"),
            ("local", {"projection": "stereographic", "pitch": 2}, "stereographic"),
        ]
        for mode, saved, expected in cases:
            with self.subTest(mode=mode, saved=saved):
                state = composition_for_mode(saved, mode)
                self.assertEqual(state["projection"], expected)
                self.assertEqual(state.get("output"), saved.get("output") if saved.get("projection") == expected else None)
        with self.assertRaises(ValueError):
            make_local_canvas({"mode": "local"}, {}, {}, "surround")

    def test_surround_rotates_about_canvas_center(self):
        base = StereoCanvas([0, 90], [-2, -2], .004, [1001, 1001], mirror_x=True)
        framed = FramedCanvas(base, {"rotation": 90})
        points = np.array([[500, 500], [600, 500], [500, 700]], float)
        rotated = framed.from_base(points)
        np.testing.assert_allclose(rotated, [[500, 500], [500, 600], [300, 500]])
        np.testing.assert_allclose(framed.to_base(rotated), points)
        np.testing.assert_allclose(framed.sky_to_pixel_points(base.pixel_to_sky_points(points)), rotated)


if __name__ == "__main__":
    unittest.main()
