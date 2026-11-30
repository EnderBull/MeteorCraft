"""Regression checks for the isolated, optional Lensfun seed experiment."""
import unittest
import xml.etree.ElementTree as ET

from scripts.diagnostics.lensfun_seed import check_xmp, measured_range, propose


class LensfunSeedTests(unittest.TestCase):
    def test_only_interpolate_inside_one_measured_group(self):
        rows = [ET.Element("distortion", model="ptlens", focal=f) for f in ("14", "18")]
        self.assertEqual(measured_range(rows, 16)[0], [14, 18])
        for focal in (14, 18):
            measured_range(rows, focal)
        with self.assertRaisesRegex(ValueError, "outside measured focal range"):
            measured_range(rows, 24)
        rows[0].set("model", "poly3")
        with self.assertRaisesRegex(ValueError, "unsupported model"):
            measured_range(rows, 16)

    def test_applied_correction_vetoes_certificate(self):
        packet = b'<x xmlns:aux="http://ns.adobe.com/exif/1.0/aux/" aux:DistortionCorrectionAlreadyApplied="True"/>'
        with self.assertRaisesRegex(ValueError, "records distortion correction"):
            check_xmp(packet)

    def test_absent_or_disabled_profile_is_not_proof(self):
        for value in (None, b'<x xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:LensProfileEnable="0"/>'):
            self.assertIsNone(check_xmp(value))

    def test_default_and_user_preset_skip_all_io(self):
        self.assertEqual(propose(None, None, None), ("disabled", None))
        self.assertEqual(propose(None, None, None, enabled=True, user_preset=True), ("user preset", None))
