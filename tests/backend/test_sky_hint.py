"""The active solver settings do not require a Qt import."""

import unittest
from unittest.mock import patch

from meteor_align.sky_hint import initial_settings


class SkyHintTests(unittest.TestCase):
    def test_metadata_and_saved_settings(self):
        project = {"sources": [{"path": "disabled", "content_role": "sky", "enabled": False},
                               {"path": "ground", "content_role": "ground"},
                               {"path": "first", "content_role": "mixed"}],
                   "catalog_solver_settings": {"sensor_width_mm": 36}}
        meta = {"time_seconds": 1, "capture_time": "2025:12:18 23:45:00", "focal_mm": 35}
        with patch("meteor_align.sky_hint.frame_metadata", return_value=meta) as read:
            settings = initial_settings(project)
        read.assert_called_once_with("first")
        self.assertEqual(settings["date"], "2025-12-18")
        self.assertEqual(settings["focal_mm"], 35)
        self.assertEqual(settings["sensor_width_mm"], 36)
        self.assertTrue(settings["blind_enabled"])

    def test_requires_sky_and_metadata(self):
        with self.assertRaisesRegex(ValueError, "含天空"):
            initial_settings({"sources": []})
        with patch("meteor_align.sky_hint.frame_metadata", return_value={}):
            with self.assertRaisesRegex(ValueError, "镜头焦距"):
                initial_settings({"sources": [{"path": "sky", "content_role": "sky"}]})


if __name__ == "__main__":
    unittest.main()
