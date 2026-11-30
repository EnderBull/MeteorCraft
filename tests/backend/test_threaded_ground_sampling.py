"""Bounded regression for threaded ground sampling and framing transforms."""
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from unittest import TestCase

import numpy as np

from meteor_align.local_framing import FramedCanvas
from meteor_align.panorama import StereoCanvas


class GroundSamplingTests(TestCase):
    def test_frame_rotation_and_inverse_preserve_points(self):
        base = StereoCanvas([12, 46], [-2, -2], .004, [1000, 1000])
        frame = FramedCanvas(base, {"rotation": 21., "zoom": .9, "vertical": 8.,
                                    "left": 7., "right": 11., "top": 5., "bottom": 13.})
        pixels = np.array([[[0., 0.], [120., 310.]], [[999., 999.], [565., 906.]]])
        rotated = (pixels - frame.center) @ frame.matrix.T - frame.low
        expected = (rotated - frame.frame_center) * .9 + frame.frame_center + frame.shift - frame.crop
        np.testing.assert_allclose(frame.from_base(pixels), expected, atol=1e-12)
        np.testing.assert_allclose(frame.to_base(expected), pixels, atol=1e-12)
        np.testing.assert_allclose(frame.to_base(expected[1, 0]), pixels[1, 0], atol=1e-12)

    def test_threaded_full_width_ground_blocks_complete_with_both_camera_paths(self):
        project = Path(__file__).resolve().parents[2]
        program = textwrap.dedent("""
            import faulthandler
            import numpy as np
            from unittest.mock import patch

            from meteor_align.astrometry import model_class
            from meteor_align.catalog_solver import vectors
            from meteor_align.ground_camera import pixels
            from meteor_align.local_framing import FramedCanvas
            from meteor_align.panorama import StereoCanvas
            from meteor_align.render_sampling import ground_coordinates
            from meteor_align.scaled_canvas import ScaledCanvas

            faulthandler.dump_traceback_later(12)
            model_class()
            from meteoralign.camera_calibration import CameraCalibrationProfile

            chart = StereoCanvas([12, 46], [-2, -2], .004, [1000, 1000])
            framed = FramedCanvas(chart, {"zoom": .9, "rotation": 7., "left": 5., "top": 4.})
            canvas = ScaledCanvas(framed, [6016, 256])
            angle = .25
            rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                                 [-np.sin(angle), 0, np.cos(angle)]])
            ground = {"poses": {"sample": rotation.tolist()}, "intrinsics": [800., 600., 400.]}
            profile = CameraCalibrationProfile(
                1200, 800, "rectilinear", 600., 400., 800., 800.,
                residual_tps_affine_x=np.zeros(3), residual_tps_affine_y=np.zeros(3),
            )
            checks = np.array([[1130, 60], [3008, 128], [4020, 180], [1400, 90], [4800, 208]])
            rays = vectors(canvas.pixel_to_sky_points(checks))
            with patch("meteor_align.performance.workers", return_value=2):
                for per_source in ({}, {"sample": profile.to_json_payload()}):
                    ground["camera_profiles"] = per_source
                    generated = ground_coordinates(canvas, ground, "sample", rows=128)
                    assert generated.shape == (256, 6016, 2)
                    assert generated.dtype == np.float32
                    expected = pixels(rays @ rotation.T, ground, "sample").astype(np.float32)
                    assert np.count_nonzero(np.isfinite(expected)) >= 4
                    np.testing.assert_allclose(generated[checks[:, 1], checks[:, 0]], expected,
                                               rtol=1e-6, atol=1e-4, equal_nan=True)
            faulthandler.cancel_dump_traceback_later()
            print("ground blocks complete", flush=True)
        """)
        completed = subprocess.run(
            [sys.executable, "-c", program], cwd=project,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"},
            capture_output=True, encoding="utf-8", timeout=20,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("ground blocks complete", completed.stdout)
