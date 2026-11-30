"""Regional imports use measurements from the local solver, even for adversarial JSON."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from meteorcraft_ui.application import calibration_actions as actions
from meteorcraft_ui.application import regional_model_validation as validation

import test_preparation_session


class RegionalImportTests(unittest.TestCase):
    setUp = test_preparation_session.PreparationSessionTest.setUp
    _photo = test_preparation_session.PreparationSessionTest._photo
    _model = test_preparation_session.PreparationSessionTest._model
    _open = test_preparation_session.PreparationSessionTest._open

    def _fixture(self, role="mixed", manual=True):
        source = self._photo("source", content_role=role, sky_edge_exclusion_required=True)
        photo = self.directory / source["path"]
        signature = self.backend.project.signature(photo)
        region_input = {"source_signature": signature, "polygon_px": [[0, 0], [59, 0], [59, 26], [0, 26]]}
        if manual:
            source["calibration_sky_region"] = region_input
        model_path = self.directory / "external-model.json"
        record = self._model(source, model_path)
        model = self.backend.astrometry.parse_model(record["payload"])
        pixels = np.array([(x, y) for y in (3, 10, 17, 24) for x in np.linspace(3, 56, 12)])
        sky = model.pixel_to_sky_points(pixels)
        pairs = [{"hip": index, "pixel": pixel.tolist(), "icrs_deg": point.tolist(), "heldout": index % 4 == 0}
                 for index, (pixel, point) in enumerate(zip(pixels, sky), 1)]
        local = {**record, "payload": {**record["payload"], "fit_pairs": pairs}}
        self._open(source, catalog_solver_settings={"focal_mm": 35, "sensor_width_mm": 36, "date": "2025-12-18"})
        captured = actions.capture(self.session)
        return captured, model_path, local

    def test_import_runs_solver_without_candidate_and_binds_current_region(self):
        captured, path, local = self._fixture()
        payload = local["payload"]
        supplied = {**payload, "fit_pairs": [], "validation": {"p95_px": 999.0}}
        self.backend.project.save_project(path, supplied)
        record, settings, missing = actions.read_model_candidate(self.session, captured, "source", path, lambda: False)
        self.assertEqual(missing, [])
        self.assertNotIn("sky_region", record)
        with patch.object(self.backend.catalog, "CatalogSolver") as solver:
            solver.return_value.solve.return_value = (local, None)
            validated = actions.validate_regional_model(self.session, captured, "source", record, settings, lambda: False)
            solver.return_value.solve.assert_called_once()
            args, kwargs = solver.return_value.solve.call_args
            self.assertEqual(args[0], captured[2]["sources"][0]["path"])
            self.assertEqual(len(args), 2)
            self.assertFalse(kwargs)
            self.assertGreater(solver.return_value.sky_mask.mean(), .5)
        self.assertLess(validated["validation"]["p95_px"], .01)
        self.assertEqual(validated["validation"]["heldout"], 12)
        self.assertEqual(validated["region_input"], captured[2]["sources"][0]["calibration_sky_region"])
        self.assertEqual(validated["sky_region"]["method"], "manual_polygon_v1")
        self.assertFalse(self.session.dirty)
        actions.apply_patches(self.session, captured, actions.imported_model_patch("source", validated))
        self.session.save()
        self.session.close()
        self.session.open(self.path)
        source = self.session.project["sources"][0]
        self.backend._check_model(source, source["astrometry"])
        self.assertEqual(source["astrometry"]["payload"], supplied)

    def test_forged_metrics_dont_rescue_shifted_model(self):
        captured, path, local = self._fixture(role="sky")
        payload = deepcopy(local["payload"])
        payload["camera_calibration_profile"]["intrinsics"]["principal_point_x_px"] = 45.
        payload["validation"] = {"heldout": 100, "p95_px": 0, "max_px": 0}
        self.backend.project.save_project(path, payload)
        record, settings, _ = actions.read_model_candidate(self.session, captured, "source", path, lambda: False)
        with patch.object(validation, "_local_solution", return_value=local):
            with self.assertRaisesRegex(ValueError, "保留星未通过"):
                actions.validate_regional_model(self.session, captured, "source", record, settings, lambda: False)
        self.assertFalse(self.session.dirty)

    def test_automatic_region_is_recomputed_and_cancellation_never_binds(self):
        captured, path, local = self._fixture(manual=False)
        record, settings, _ = actions.read_model_candidate(self.session, captured, "source", path, lambda: False)
        probability = np.full((320, 320), .01, dtype=np.float32)
        probability[:224, :] = 1.
        with patch.object(self.backend.region, "segment_probability", return_value=probability), patch.object(
            validation, "_local_solution", return_value=local,
        ) as solve:
            validated = actions.validate_regional_model(self.session, captured, "source", record, settings, lambda: False)
            self.assertIsNone(validated["region_input"])
            self.assertEqual(validated["sky_region"]["threshold"], .95)
            solve.reset_mock()
            with self.assertRaises(InterruptedError):
                actions.validate_regional_model(self.session, captured, "source", record, settings, lambda: True)
            solve.assert_not_called()
        self.assertFalse(self.session.dirty)

    def test_wrong_region_missing_holdout_and_changed_photo_rejected(self):
        captured, path, local = self._fixture()
        record, settings, _ = actions.read_model_candidate(self.session, captured, "source", path, lambda: False)
        original_pairs = local["payload"]["fit_pairs"]
        local["payload"]["fit_pairs"] = [pair for pair in original_pairs if pair["hip"] != 4]
        with patch.object(validation, "_local_solution", return_value=local):
            with self.assertRaisesRegex(ValueError, "对应不足"):
                actions.validate_regional_model(self.session, captured, "source", record, settings, lambda: False)
            local["payload"]["fit_pairs"] = deepcopy(original_pairs)
            local["payload"]["fit_pairs"][0]["pixel"][1] = 39
            with self.assertRaisesRegex(ValueError, "对应不足"):
                actions.validate_regional_model(self.session, captured, "source", record, settings, lambda: False)
            local["payload"]["fit_pairs"] = original_pairs
            validated = actions.validate_regional_model(self.session, captured, "source", record, settings, lambda: False)
        photo = self.directory / "source.tif"
        with photo.open("ab") as writer:
            writer.write(b"fixture-original-changed")
        with self.assertRaisesRegex(actions.ProjectError, "原图已变化"):
            actions.apply_patches(self.session, captured, actions.imported_model_patch("source", validated))
        self.assertFalse(self.session.dirty)

    def test_wide_import_requires_edge_holdout_even_with_small_residuals(self):
        captured, path, local = self._fixture()
        record, settings, _ = actions.read_model_candidate(self.session, captured, "source", path, lambda: False)
        wide_settings = {**settings, "focal_mm": 14.0}
        with patch.object(validation, "_local_solution", return_value=local):
            with self.assertRaisesRegex(ValueError, "边缘独立保留星覆盖不足"):
                actions.validate_regional_model(self.session, captured, "source", record, wide_settings, lambda: False)
        self.assertFalse(self.session.dirty)
