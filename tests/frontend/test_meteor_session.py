"""Verify real detector and mapped review on small read-only synthetic TIFFs."""

import hashlib
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import tifffile

from tests.frontend.package_fixture import read_project, write_project
from meteorcraft_ui.application import calibration_actions, reference_actions
from meteorcraft_ui.application.session import ProjectError, ProjectSession


class MeteorSessionTest(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[2]
        cache = Path(os.environ.get("METEORCRAFT_TEST_CACHE_ROOT", root / ".cache" / "meteor-data"))
        cache.mkdir(parents=True, exist_ok=True)
        temp = TemporaryDirectory(prefix="meteor-session-", dir=cache)
        self.addCleanup(temp.cleanup)
        self.root = root
        self.folder = Path(temp.name)
        self.path = self.folder / "review.mcproj"
        self.session = ProjectSession(root)
        self.addCleanup(self.session.close)
        self.backend = self.session._backend

    def _project(self, *, located=True, trails=True, region=None, bind_region=True,
                 curved=False, external_rgb=False, offset=0, polygons=None, embedded_model=False):
        from PIL import ImageCms
        from meteor_align.astrometry import model_class
        from meteor_align.sky_region import make_sky_region

        cls = model_class()
        from meteoralign.camera_calibration import CameraCalibrationProfile
        from meteoralign.frame_astrometry import FramePose

        def payload(horizontal_offset=0):
            profile = CameraCalibrationProfile(
                512, 384, "rectilinear", 255.5 + horizontal_offset, 191.5, 420., 420.,
                residual_tps_affine_x=np.zeros(3), residual_tps_affine_y=np.zeros(3),
            )
            pose = FramePose(np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]]))
            return cls(512, 384, pose, profile).to_json_payload()

        source = self.folder / "original.tif"
        pixels = np.full((384, 512, 3), 700, dtype=np.uint16)
        if curved:
            x = np.arange(140, 361)
            y = 145 + .45 * (x - 140) + .0013 * (x - 250) ** 2
            points = np.column_stack((x, np.rint(y))).astype(np.int32)
            cv2.polylines(pixels, [points], False, (65535,) * 3, 1)
        elif trails:
            cv2.line(pixels, (140, 145), (360, 245), (65535,) * 3, 1)
        linear = {"producer": "meteor_align_local_v1", "color_encoding": "linear_srgb"}
        tifffile.imwrite(source, pixels, photometric="rgb", metadata=linear)

        target = self.folder / "external.tif"
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        if external_rgb:
            tifffile.imwrite(target, np.full((384, 512, 3), 80, np.uint8),
                             photometric="rgb", iccprofile=icc)
        else:
            rgba = np.full((384, 512, 4), (900, 900, 900, 65535), np.uint16)
            rgba[-4:, :, 3] = 0
            tifffile.imwrite(target, rgba, photometric="rgb", extrasamples="unassalpha", iccprofile=icc)
        target_model = self.folder / "external-model.json"
        self.backend.save(target_model, payload(offset))

        if polygons is None:
            polygons = [[[100, 100], [110, 100], [110, 110], [100, 110]]]
        entry = dict(id="trail", path=source.name, usage="both", enabled=True, base_enabled=True,
                     meteor_enabled=True, content_role="sky", unknown={"kept": True}, polygons=polygons,
                     expansion_px=0, feather_px=12)
        files = None
        if located:
            entry["astrometry"] = dict(payload=payload(), image_signature=self.backend.signature(source))
            if embedded_model:
                files = self.folder / "fixture-assets"
                files.mkdir()
                origin = files / "source-model.json"
                self.backend.save(origin, entry["astrometry"]["payload"])
                entry["astrometry"]["origin"] = str(origin)
        if region is not None:
            entry["content_role"] = "mixed"
            entry["calibration_sky_region"] = {"source_signature": self.backend.signature(source),
                                               "polygon_px": region}
            if located and bind_region:
                _, record = make_sky_region(source, entry["calibration_sky_region"])
                entry["astrometry"].update(region_input=entry["calibration_sky_region"], sky_region=record)
        project = dict(schema_version=1, name="review", reference="", sources=[entry],
                       meteorcraft_ui={"unknown": "kept"})
        write_project(self.path, project, files)
        self.session.open(self.path)
        record = reference_actions.inspect_image(self.session, target)
        reference_actions.apply(self.session, calibration_actions.capture(self.session), record)
        captured = calibration_actions.capture(self.session)
        record, model = reference_actions.inspect_model(self.session, captured, target_model)
        reference_actions.apply(self.session, captured, record, model)
        self.session.save()
        self.assertTrue(self.session.meteor_status["can_detect"])
        return source, target, polygons

    def _run(self, kind, settings=None, cancelled=False):
        request = self.session.create_processing_request(kind, settings=settings)
        result = self.session.run_processing_request(request)
        if result["state"] == "launch":
            spec = result["process"]
            child = subprocess.run([spec["program"], *spec["arguments"]], cwd=spec["working_directory"],
                                   env={**os.environ, **spec["environment"]}, capture_output=True, encoding="utf-8")
            self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
            self.assertIn("METEOR_FRAME", child.stdout)
            self.assertFalse(list(Path(result["output"]).glob("*.jpg")))
            result = self.session.collect_processing_result(request, result, child.returncode, cancelled)
        elif cancelled:
            result["state"] = "cancelled"
        summary = self.session.apply_processing_result(request, result)
        self.assertEqual(summary["state"], "cancelled" if cancelled else "completed", summary)
        return summary

    def _review(self):
        return self.session.project["meteorcraft_ui"]["meteor_review"]

    def test_real_detection_preview_and_adoption_preserve_both_and_manual_regions(self):
        source, target, polygons = self._project()
        before = [hashlib.sha256(p.read_bytes()).digest() for p in (source, target)]
        self._run("meteor_detect")
        ready = self._review()
        self._run("meteor_detect", cancelled=True)
        self.assertEqual(ready, self._review())
        frame = self._review()["frames"]["trail"]
        self.assertEqual(frame["status"], "candidates")
        self.assertNotIn("alignment_error", frame)
        candidate, = frame["candidates"]
        self.assertGreater(candidate["length_px"], 220)
        self.assertFalse(self.session.meteor_status["can_adopt"])
        self.session.set_meteor_candidate_decision("trail", candidate["id"], "accepted")
        self.assertTrue(self.session.history_step())
        self.assertEqual(self._review()["frames"]["trail"]["candidates"][0]["status"], candidate["status"])
        self.assertTrue(self.session.history_step(redo=True))
        self.assertEqual(self._review()["frames"]["trail"]["candidates"][0]["status"], "accepted")
        self.session.set_meteor_selection_parameters("trail", {"expansion_px": 2, "feather_px": 4})
        self.assertTrue(self.session.meteor_status["can_adopt"])
        for view in ("source", "aligned", "composite"):
            result = self._run("meteor_preview", dict(source_id="trail", candidate_id=candidate["id"], view=view))
            preview = result["pixels"]
            self.assertEqual(preview.shape, (384, 512, 3 if view == "source" else 4))
            self.assertEqual(preview.dtype, np.uint8)
            if view == "aligned":
                self.assertGreater(preview[:, :, 3].max(), 0)
        request = self.session.create_processing_request("meteor_adopt")
        late = self.session.run_processing_request(request)
        self.session.set_meteor_selection_parameters("trail", {"feather_px": 5})
        self.assertEqual(self.session.apply_processing_result(request, late)["state"], "stale")
        self.assertFalse(self._review()["frames"]["trail"]["candidates"][0]["applied"])
        self._run("meteor_adopt")
        self.assertTrue(self._review()["frames"]["trail"]["candidates"][0]["applied"])
        self.session.save()
        self.session.close()
        self.session.open(self.path)
        self.assertTrue(self.session.meteor_status["valid_base"])
        self.assertEqual(self._review()["status"], "applied")
        adopted = self._review()["frames"]["trail"]["candidates"][0]
        self.assertTrue(adopted["applied"])
        self.assertNotIn(adopted["polygon"], polygons)
        self.assertFalse(self.session.project["meteorcraft_ui"]["material_stale"]["meteor"])
        saved = read_project(self.path)
        self.assertEqual(saved["sources"][0]["polygons"], polygons)
        self.assertEqual(saved["sources"][0]["path"], str(source))
        self.assertEqual(saved["sources"][0]["unknown"], {"kept": True})
        self.assertEqual(saved["meteorcraft_ui"]["unknown"], "kept")
        self.assertEqual(before, [hashlib.sha256(p.read_bytes()).digest() for p in (source, target)])
        record = reference_actions.inspect_image(self.session, target)
        reference_actions.apply(self.session, calibration_actions.capture(self.session), record)
        self.assertEqual(self._review()["status"], "stale")
        self.assertFalse(self._review()["frames"]["trail"]["candidates"][0]["applied"])
        with self.assertRaises(ProjectError):
            self.session.create_processing_request("meteor_adopt")

    def test_ready_review_with_embedded_model_survives_copy_and_rechecks_external_photo(self):
        photo, _, _ = self._project(embedded_model=True)
        self._run("meteor_detect")
        self.session.set_meteor_candidate_decisions("trail", "accepted")
        self.assertEqual(self._review()["status"], "ready")
        expected = self._review()["frames"]["trail"]["candidates"]
        self.session.save()

        copy_path = self.folder / "alternate.mcproj"
        self.session.save_as(copy_path)
        for reopen in (False, True):
            if reopen:
                self.session.close()
                self.session.open(copy_path)
            origin = Path(self.session.project["sources"][0]["astrometry"]["origin"])
            self.assertTrue(origin.is_relative_to(self.session.files_dir))
            self.assertTrue(origin.is_file())
            self.assertEqual(self._review()["status"], "ready")
            self.assertEqual(self._review()["frames"]["trail"]["candidates"], expected)
            self.assertTrue(self.session.meteor_status["can_adopt"])

        self.session.close()
        with photo.open("ab") as edited:
            edited.write(b"external edit")
        self.session.open(copy_path)
        self.assertEqual(self._review()["status"], "stale")
        self.assertFalse(self.session.meteor_status["can_adopt"])

    def test_composite_downsamples_transparent_reference_without_darkening_edges(self):
        backend = self.backend.meteors
        base = np.zeros((4, 3200, 4), np.uint16)
        base[:, :1599] = (50000, 30000, 15000, 65535)
        request = {"snapshot": {"reference": "base.tif", "sources": []}, "review": {}}
        with (
            patch.object(backend, "image_info", return_value=([3200, 4], "linear")),
            patch.object(backend.pixels, "read_pixels", return_value=base),
            patch.object(backend.astrometry, "mapping_factory"),
        ):
            result, original_size = backend._composite(request, lambda *_: None, lambda: False)

        self.assertEqual(original_size, [3200, 4])
        self.assertEqual(result.shape, (2, 1600, 4))
        self.assertEqual(result[0, 799, 3], 128)
        np.testing.assert_array_equal(result[0, 799, :3], result[0, 798, :3])
        np.testing.assert_array_equal(result[0, 800], [0, 0, 0, 0])

    def test_changed_sky_region_does_not_reuse_old_calibration(self):
        self._project(region=[[0, 0], [511, 0], [511, 350], [0, 350]], bind_region=False)
        self._run("meteor_detect")
        frame = self._review()["frames"]["trail"]
        self.assertEqual(frame["failure_stage"], "locate")
        self.assertNotIn("astrometry", frame)

    def test_mixed_source_candidate_crossing_exclusion_cannot_be_adopted(self):
        self._project(region=[[0, 0], [511, 0], [511, 220], [0, 220]])
        self._run("meteor_detect")
        frame = self._review()["frames"]["trail"]
        self.assertIn("已排除", frame["alignment_error"])
        self.assertNotIn("mapped_polygon", frame["candidates"][0])
        self.session.set_meteor_candidate_decisions("", "accepted")
        self.assertFalse(self.session.meteor_status["can_adopt"])

    def test_corrupt_review_is_reopened_as_stale_without_unsafe_geometry(self):
        self._project()
        self._run("meteor_detect")
        self.session.save()
        self.session.close()
        project = read_project(self.path)
        candidate = project["meteorcraft_ui"]["meteor_review"]["frames"]["trail"]["candidates"][0]
        candidate["polygon"] = [[0, 0], [1, 1], ["wrong", 2]]
        write_project(self.path, project)
        self.session.open(self.path)
        self.assertEqual(self._review()["status"], "stale")
        self.assertFalse(self._review()["frames"])
        self.assertTrue(self.session.meteor_status["can_detect"])
        self.assertFalse(self.session.meteor_status["can_adopt"])

    def test_missing_model_cannot_adopt_retained_candidate(self):
        self._project(located=False)
        self._run("meteor_detect")
        frame = self._review()["frames"]["trail"]
        self.assertEqual(frame["failure_stage"], "locate")
        self.session.set_meteor_candidate_decisions("", "accepted")
        self.assertFalse(self.session.meteor_status["can_adopt"])
        with self.assertRaises(ProjectError):
            self.session.create_processing_request("meteor_adopt")
        self.session.set_meteor_candidate_decisions("", "rejected")
        self.assertTrue(self.session.meteor_status["can_adopt"])
        self._run("meteor_adopt")
        self.assertFalse(self._review()["frames"]["trail"]["candidates"][0]["applied"])


if __name__ == "__main__":
    unittest.main()
