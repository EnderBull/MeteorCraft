"""Exercise selected reference persistence and restored ownership validation."""

import unittest

import numpy as np
import tifffile

from meteorcraft_ui.application import calibration_actions, reference_actions
from meteorcraft_ui.application.meteors import base_record
import test_preparation_session


class ReferenceRegionsTest(unittest.TestCase):
    setUp = test_preparation_session.PreparationSessionTest.setUp
    _open = test_preparation_session.PreparationSessionTest._open
    _photo = test_preparation_session.PreparationSessionTest._photo
    _model = test_preparation_session.PreparationSessionTest._model

    def test_external_reference_survives_reopen_and_checks_both_signatures(self):
        picture = self._photo("底图")
        path = self.directory / picture["path"]
        model_path = self.directory / "模型.json"
        self._model(picture, model_path)
        pixels = np.arange(7200, dtype=np.uint8).reshape(40, 60, 3)
        tifffile.imwrite(path, pixels, photometric="rgb")
        self._open()
        reference_actions.apply(self.session, calibration_actions.capture(self.session),
                                reference_actions.inspect_image(self.session, path))
        self.assertIsNone(base_record(self.session.project, self.session._backend))
        captured = calibration_actions.capture(self.session)
        record, model = reference_actions.inspect_model(self.session, captured, model_path)
        self.assertEqual(record["size"], [60, 40])
        reference_actions.apply(self.session, captured, record, model)
        self.session.save()
        self.session.close()
        self.session.open(self.path)
        self.assertEqual(base_record(self.session.project, self.session._backend), model)
        self.assertTrue(np.array_equal(tifffile.imread(path), pixels))
        model_path.write_bytes(model_path.read_bytes() + b" ")
        self.assertIsNone(base_record(self.session.project, self.session._backend))

    def test_external_straight_alpha_tiff_can_bind_a_model(self):
        picture = self._photo("透明底图")
        path = self.directory / picture["path"]
        model_path = self.directory / "透明底图模型.json"
        self._model(picture, model_path)
        pixels = np.full((40, 60, 4), 25000, dtype=np.uint16)
        pixels[:, 12:21, 3] = 0
        tifffile.imwrite(path, pixels, photometric="rgb", extrasamples=["UNASSALPHA"])
        before = path.read_bytes()
        self._open()
        with self.assertRaisesRegex(ValueError, "RGB TIFF"):
            self.backend.astrometry.inspect_model(model_path, path)
        reference_actions.apply(self.session, calibration_actions.capture(self.session),
                                reference_actions.inspect_image(self.session, path))
        captured = calibration_actions.capture(self.session)
        record, model = reference_actions.inspect_model(self.session, captured, model_path)
        reference_actions.apply(self.session, captured, record, model)
        self.assertEqual(base_record(self.session.project, self.session._backend), model)
        self.assertEqual(record["size"], [60, 40])
        self.assertEqual(path.read_bytes(), before)

    def test_reference_switch_clears_export_check_and_clip_confirmation(self):
        picture = self._photo("新底图")
        path = self.directory / picture["path"]
        self._open()
        self.session.set_export_settings({"route": "B", "background": False})
        active = self.session._active
        active.export_settings["clipped_confirmation"] = "a" * 64
        active.export_inspection = {"key": "old inspection"}
        active.export_delivery = {"key": "old delivery"}
        request = self.session.create_processing_request("export_inspect")
        record = reference_actions.inspect_image(self.session, path)
        reference_actions.apply(self.session, calibration_actions.capture(self.session), record)
        self.assertIsNone(active.export_inspection)
        self.assertIsNone(active.export_delivery)
        self.assertNotIn("clipped_confirmation", active.export_settings)
        self.assertEqual(active.export_settings["route"], "B")
        self.assertFalse(active.export_settings["background"])
        self.assertIsNot(active.export_token, request["token"])
        result = self.session.apply_processing_result(request, {"kind": "export_inspect", "state": "completed"})
        self.assertEqual(result["state"], "stale")
