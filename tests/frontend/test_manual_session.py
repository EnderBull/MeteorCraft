"""Check hand-drawn source polygons independently of automated meteor review."""

import copy
import hashlib
import os
import subprocess
import unittest

import numpy as np
import tifffile

from tests.frontend.package_fixture import read_project, write_project
import test_meteor_session
from meteorcraft_ui.application.session import ProjectError


class ManualSessionTest(unittest.TestCase):
    setUp = test_meteor_session.MeteorSessionTest.setUp
    _project = test_meteor_session.MeteorSessionTest._project
    _meteor_run = test_meteor_session.MeteorSessionTest._run
    _review = test_meteor_session.MeteorSessionTest._review

    def _run(self, kind, settings=None):
        request = self.session.create_processing_request(kind, settings=settings)
        result = self.session.run_processing_request(request)
        if result["state"] == "launch":
            process = result["process"]
            child = subprocess.run([process["program"], *process["arguments"]], cwd=process["working_directory"],
                                   env={**os.environ, **process["environment"]}, capture_output=True,
                                   encoding="utf-8", errors="replace", timeout=100)
            result = self.session.collect_processing_result(request, result, child.returncode, False)
        return self.session.apply_processing_result(request, result)

    def test_manual_only_views_reopen_and_export(self):
        source, reference, old = self._project()
        self.assertTrue(self.session.meteor_status["valid_base"])
        edit = self.session.create_manual_edit("trail")
        record = self._run("meteor_preview", {"source_id": "trail", "view": "source", "candidate_id": "manual:0"})
        self.assertEqual(record["record"]["signature"], edit["signature"])
        self.assertEqual(edit["source_size"], [512, 384])
        self.assertFalse(self.session.dirty)
        new = [[180, 150], [195, 145], [240, 166], [219, 176]]
        for invalid in ([[1, 1], [8, 8], [8, 1], [1, 8]], [[1, 1], [2, 2], [3, 3]],
                        [[0, 0], [512, 0], [4, 12]], [[0, 0], [1, 0], [0, 1]]):
            with self.assertRaises(ProjectError):
                self.session.apply_manual_edit(edit, [*old, invalid])
        self.assertFalse(self.session.dirty)
        self.assertTrue(self.session.apply_manual_edit(edit, [*old, new])["changed"])
        with self.assertRaises(ProjectError):
            self.session.apply_manual_edit(edit, [*old, new])

        self.session.set_manual_selection_parameters("trail", {"expansion_px": 2, "feather_px": 0})
        for view in ("aligned", "composite"):
            result = self._run("meteor_preview", {"source_id": "trail", "view": view, "candidate_id": "manual:1"})
            self.assertEqual(result["state"], "completed", result)
            self.assertTrue(np.any(result["pixels"][:, :, 3]))
        self.session.save()
        self.session.close()
        self.session.open(self.path)
        self.assertTrue(self.session.meteor_status["valid_base"])
        self.assertEqual(self.session.manual_selection_status("trail")["polygons"], [*old, new])
        output = self.folder / "delivery"
        output.mkdir()
        self.session.set_export_settings({"route": "B", "background": False, "output_directory": str(output)})
        result = self._run("export_run")
        self.assertEqual(result["state"], "completed", result)
        self.assertEqual(len(result["delivery"]["files"]), 3)
        self.assertEqual(self.session.undo_manual_selection("trail")["polygons"], old)
        edit = self.session.create_manual_edit("trail")
        self.session.set_material_enabled("trail", "meteor", False)
        self.session.set_material_enabled("trail", "meteor", True)
        with self.assertRaises(ProjectError):
            self.session.apply_manual_edit(edit, [*old, new])

    def test_curved_automatic_polygon_views_adopt_reopen_and_export_preserve_manual(self):
        source, reference, manual = self._project(curved=True)
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        self._meteor_run('meteor_detect')
        candidates = self._review()['frames']['trail']['candidates']
        self.assertTrue(candidates)
        curved = next((candidate for candidate in candidates if len(candidate['polygon']) > 4), None)
        self.assertIsNotNone(curved)
        for candidate in candidates:
            self.session.set_meteor_candidate_decision('trail', candidate['id'], 'accepted')
        for view in ('source', 'aligned', 'composite'):
            result = self._meteor_run('meteor_preview', dict(source_id='trail', candidate_id=curved['id'], view=view))
            self.assertEqual(result['pixels'].shape[:2], (384, 512))
            if view == 'aligned':
                self.assertGreater(result['pixels'][:, :, 3].max(), 0)
        self._meteor_run('meteor_adopt')
        adopted = self._review()['frames']['trail']['candidates']
        self.session.save()
        self.session.close()
        self.session.open(self.path)
        self.assertEqual(self._review()['frames']['trail']['candidates'], adopted)
        self.assertEqual(self.session.project['sources'][0]['polygons'], manual)
        output = self.folder / 'curved-delivery'
        output.mkdir()
        self.session.set_export_settings(dict(route='B', background=False, output_directory=str(output)))
        result = self._run('export_run')
        self.assertEqual(result['state'], 'completed', result)
        self.assertEqual(len(result['delivery']['files']), 3)
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), source_hash)

    def test_automatic_review_survives_manual_changes_and_replaced_image_cannot_apply(self):
        source, reference, old = self._project()
        self._meteor_run("meteor_detect")
        self.session.set_meteor_candidate_decisions("trail", "accepted")
        self._meteor_run("meteor_adopt")
        review = copy.deepcopy(self._review())
        edit = self.session.create_manual_edit("trail")
        polygon = [[80, 80], [92, 80], [92, 91]]
        self.session.apply_manual_edit(edit, [*old, polygon])
        self.assertEqual(self._review(), review)
        self.session.save()
        edit = self.session.create_manual_edit("trail")
        pixels = tifffile.imread(source)
        pixels[0, 0, 0] += 1
        tifffile.imwrite(source, pixels, photometric="rgb",
                         metadata={"producer": "meteor_align_local_v1", "color_encoding": "linear_srgb"})
        with self.assertRaises(ProjectError):
            self.session.apply_manual_edit(edit, [*old, polygon])
        self.session.close()
        self.session.open(self.path)
        self.assertIn("原图已变化", self.session.manual_selection_status("trail")["reason"])
        current = self.session.create_manual_edit("trail")
        with self.assertRaises(ProjectError):
            self.session.apply_manual_edit(current, [*old, polygon])
        self.session.close()
        saved = read_project(self.path)
        saved["sources"][0]["astrometry"]["image_signature"] = self.backend.signature(source)
        saved["meteorcraft_ui"].pop("meteor_review")
        write_project(self.path, saved)
        self.session.open(self.path)
        self.session.set_export_settings({"route": "B", "output_directory": str(self.folder)})
        inspection = self._run("export_inspect")["inspection"]
        self.assertFalse(inspection["can_export"], inspection)
        self.assertEqual(inspection["size"], [512, 384])
        self.assertIn("人工选区对应的原图已变化", inspection["message"])
