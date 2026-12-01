"""Exercise worker-to-session merge and prepare publication with small TIFFs."""

import hashlib
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import tifffile

from tests.frontend.package_fixture import read_project, write_project
from meteorcraft_ui.application.session import ProjectSession


class PreparationSessionTest(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[2]
        cache = Path(os.environ.get("METEORCRAFT_TEST_CACHE_ROOT", root / ".cache" / "preparation-data"))
        cache.mkdir(parents=True, exist_ok=True)
        temporary = TemporaryDirectory(prefix="preparation-test-", dir=cache)
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name).resolve()
        self.session = ProjectSession(root)
        self.addCleanup(self.session.close)
        self.backend = self.session._backend.preparation
        self.path = self.directory / "旧工程.mcproj"

    def _photo(self, name, **source):
        path = self.directory / (name + ".tif")
        tifffile.imwrite(path, np.zeros((40, 60, 3), np.uint16), photometric="rgb",
                         metadata={"capture_time": "2025:12:18 23:45:00", "focal_mm": 35})
        return {"id": name, "path": path.name, "usage": "both", "unknown_field": ["留存"], **source}

    def _open(self, *sources, **fields):
        write_project(self.path, {
            "schema_version": 1, "name": self.path.stem, "reference": "", "sources": list(sources),
            "meteorcraft_ui": {"unknown_field": {"留存": True}}, "unknown_field": {"留存": True},
            **fields,
        })
        self.session.open(self.path)

    def _suggestion(self, source):
        return {
            "image_signature": self.backend.project.signature(source["path"]), "reason": "合成证据",
            "suggested_role": "sky", "confidence": "中", "method": "skyseg-and-stars-v3",
            "sky_edge_exclusion_suggested": True,
        }

    def test_wide_metadata_reaches_solver_with_fov_validation_intact(self):
        snapshot = {"sources": [{"id": "wide", "path": "wide.tif", "content_role": "sky"}]}
        metadata = {"focal_mm": 14, "sensor_width_mm": 36,
                    "capture_time": "2026:01:01 20:00:00", "time_seconds": 1}
        with patch.object(self.backend.batch, "frame_metadata", return_value=metadata):
            result = self.backend._settings(snapshot, {}, lambda: False)
        self.assertEqual(result["missing"], [])
        self.assertEqual(result["settings"]["focal_mm"], 14.)
        self.backend.catalog.validate_settings(result["settings"])
        with self.assertRaises(ValueError):
            self.backend.catalog.validate_settings(dict(result["settings"], sensor_width_mm=60))

    def test_saved_surround_mode_restores_relative_guidance(self):
        from meteorcraft_ui.ui.materials import base_position_step
        self._open(self._photo("frame1", content_role="mixed"), self._photo("frame2", content_role="sky"))
        self.session.set_panorama_mode("surround")
        self.session.save()
        self.session.open(self.path)
        self.assertTrue(self.session.project["panorama_mode_confirmed"])
        self.assertEqual(base_position_step(self.session.project, self.path.parent), "relative")

    def _model(self, source, path, **fields):
        self.backend.astrometry.model_class()
        from meteoralign.camera_calibration import CameraCalibrationProfile
        from meteoralign.frame_astrometry import FrameAstrometricModel, FramePose

        profile = CameraCalibrationProfile(
            60, 40, "rectilinear", 30., 20., 60., 60.,
            residual_tps_affine_x=np.zeros(3), residual_tps_affine_y=np.zeros(3),
        )
        payload = FrameAstrometricModel(60, 40, FramePose(np.eye(3)), profile).to_json_payload()
        self.backend.project.save_project(path, payload)
        return {**self.backend.astrometry.inspect_model(path, self.directory / source["path"]), **fields}

    def test_classification_partial_preserves_manually_confirmed_and_original_paths(self):
        manual = self._photo("人工", content_role="ground", role_confirmed_by="user")
        unknown = self._photo("旧角色", content_role="legacy-role")
        waiting = self._photo("未执行")
        self._open(manual, unknown, waiting)
        images = [self.directory / item["path"] for item in (manual, unknown, waiting)]
        hashes = [hashlib.sha256(image.read_bytes()).digest() for image in images]
        request = self.session.create_processing_request("classify")
        self.assertEqual(request["snapshot"]["sources"][1]["content_role"], "unclassified")
        with patch.object(self.backend.classifier, "classification_for", side_effect=self._suggestion) as classify:
            result = self.session.run_processing_request(request, cancelled=lambda: classify.call_count == 2)
        summary = self.session.apply_processing_result(request, result)
        self.assertEqual(summary["state"], "cancelled")
        self.assertTrue(summary["partial"])
        self.assertEqual(summary["counts"], {"retained": 1, "classified": 1})
        self.session.save()
        self.session.close()
        self.session.open(self.path)
        raw = read_project(self.path)
        self.assertEqual(raw["unknown_field"], {"留存": True})
        self.assertEqual(raw["sources"][0]["content_role"], "ground")
        self.assertEqual(raw["sources"][0]["role_confirmed_by"], "user")
        self.assertEqual(raw["sources"][1]["role_confirmed_by"], "automatic_intake")
        self.assertTrue(raw["sources"][1]["sky_edge_exclusion_required"])
        self.assertEqual(raw["sources"][1]["path"], str(self.directory / unknown["path"]))
        self.assertEqual(raw["sources"][1]["unknown_field"], ["留存"])
        self.assertNotIn("classification_suggestion", raw["sources"][2])
        self.assertEqual(raw["meteorcraft_ui"]["material_stale"], {"base": True, "meteor": True})
        self.assertEqual(hashes, [hashlib.sha256(image.read_bytes()).digest() for image in images])

    def test_rejects_new_role_and_changed_photo_and_clears_no_candidates(self):
        source = self._photo("图")
        self._open(source)
        with patch.object(self.backend.classifier, "classification_for", side_effect=self._suggestion):
            request = self.session.create_processing_request("classify")
            result = self.session.run_processing_request(request)
            self.session.set_material_role("图", "unclassified")
            self.assertEqual(self.session.apply_processing_result(request, result)["state"], "stale")
            request = self.session.create_processing_request("classify")
            result = self.session.run_processing_request(request)
        photo = self.directory / source["path"]
        with photo.open("ab") as stream:
            stream.write(b"\0")
        self.assertEqual(self.session.apply_processing_result(request, result)["state"], "stale")
        self.assertNotIn("classification_suggestion", self.session.project["sources"][0])
        self.assertEqual(self.session.project["sources"][0]["role_confirmed_by"], "user")

    def test_solve_validates_reuse_persists_settings_and_keeps_old_model_on_failure(self):
        success = self._photo("新定位", content_role="sky")
        old = self._photo("旧定位", content_role="mixed")
        old["astrometry"] = self._model(old, self.directory / "legacy-model.json")
        ground = self._photo("地景", content_role="ground")
        pending = self._photo("待分类")
        self._open(success, ground, old, pending, catalog_solver_settings={"hint_regions": [[10, 20]]})
        request = self.session.create_processing_request("settings")
        result = self.session.apply_processing_result(request, self.session.run_processing_request(request))
        self.assertEqual(result["missing"], ["sensor_width_mm"])
        self.assertEqual(result["settings"]["date"], "2025-12-18")
        self.assertEqual(result["settings"]["focal_mm"], 35.)
        self.assertFalse(self.session.dirty)

        def solve(snapshot, settings, output, on_result, progress, cancelled):
            self.assertEqual([source["id"] for source in snapshot["sources"]], ["新定位", "地景", "旧定位"])
            self.assertNotIn("astrometry", snapshot["sources"][2])
            for key in ("batch_neighbors", "independent", "reuse_existing"):
                self.assertTrue(settings[key])
            self.assertEqual(settings["hint_regions"], [[30., 40.]])
            self.assertEqual(settings["ra_deg"], 30.)
            self.assertEqual(settings["dec_deg"], 40.)
            record = self._model(success, output / "new-model.json")
            on_result(0, record, {"id": "新定位", "status": "solved"})
            on_result(2, None, {"id": "旧定位", "status": "failed", "reason": "星点不足"})
            snapshot["auto_attempts_v2"]["test-attempt"] = {"id": "旧定位", "status": "failed"}
            return {"status": "completed_with_failures", "cached_attempts": 2}

        request = self.session.create_processing_request(
            "solve", settings={"sensor_width_mm": 36, "reuse_existing": False,
                               "hint_search_enabled": True, "ra_deg": 30., "dec_deg": 40.},
        )
        with patch.object(self.backend.catalog, "run_catalog_job", side_effect=solve):
            summary = self.session.apply_processing_result(request, self.session.run_processing_request(request))
        self.assertEqual(summary["counts"], {"solved": 1, "failed": 1, "skipped": 2})
        self.assertIn("2", summary["message"])
        self.session.save()
        raw = read_project(self.path)
        self.assertEqual(raw["sources"][2]["astrometry"], old["astrometry"])
        self.assertEqual(raw["sources"][2]["last_catalog_solve"]["reason"], "星点不足")
        model = raw["sources"][0]["astrometry"]["origin"]
        self.assertTrue(model.startswith("files/outputs/"))
        self.session.close()
        self.session.open(self.path)
        self.assertTrue(Path(self.session.project["sources"][0]["astrometry"]["origin"]).is_file())
        self.assertEqual(raw["catalog_solver_settings"]["sensor_width_mm"], 36)
        self.assertIn("test-attempt", raw["auto_attempts_v2"])

if __name__ == "__main__":
    unittest.main()
