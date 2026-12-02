"""Exercise real external-base and merged-layer delivery without touching originals."""

import hashlib
import json
import os
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

import test_meteor_session


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ExportCase:
    def _deliver(self, request=None):
        request = request or self.session.create_processing_request("export_run")
        launch = self.session.run_processing_request(request)
        self.assertEqual(launch["state"], "launch", launch)
        process = launch["process"]
        child = subprocess.run([process["program"], *process["arguments"]], cwd=process["working_directory"],
                               env={**os.environ, **process["environment"]}, capture_output=True,
                               encoding="utf-8", errors="replace", timeout=100)
        self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
        result = self.session.collect_processing_result(request, launch, child.returncode, False)
        self.assertEqual(result["state"], "completed", result)
        self.assertFalse(Path(result["_target"]).exists())
        return request, launch, result


    def _interrupt_and_resume(self, total):
        from meteorcraft_ui.backend.tasks import inspect_recovery, resume_request

        request = self.session.create_processing_request("export_run")
        launch = self.session.run_processing_request(request)
        self.assertEqual(launch["state"], "launch", launch)
        process = launch["process"]
        entry, output, _ = process["arguments"][-3:]
        stop_after_slot = """
import json, sys
from pathlib import Path
from scripts import meteorcraft_export_job as worker
from meteor_align.local_checkpoint import LocalCheckpoint

write = LocalCheckpoint.write
def write_then_stop(self, *args):
    write(self, *args)
    raise InterruptedError("fixture stopped after a durable checkpoint")

LocalCheckpoint.due = lambda self, index, total: True
LocalCheckpoint.write = write_then_stop
try:
    worker.run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), Path(sys.argv[2]))
except InterruptedError:
    sys.exit(86)
"""
        child = subprocess.run([process["program"], "-c", stop_after_slot, entry, output],
                               cwd=process["working_directory"], env={**os.environ, **process["environment"]},
                               capture_output=True, encoding="utf-8", errors="replace", timeout=100)
        self.assertEqual(child.returncode, 86, child.stdout + child.stderr)
        stopped = self.session.collect_processing_result(request, launch, child.returncode, True)
        self.assertEqual(self.session.apply_processing_result(request, stopped)["state"], "cancelled")
        record = dict(kind="export_run", state="cancelled", output=output)
        backend = self.session._backend
        checked = inspect_recovery(backend.panorama, request, record, export=backend.export)
        self.assertEqual((checked.get("index"), checked.get("total")), (1, total), checked)
        forged = {**record, "output": str(Path(launch["staging_directory"]))}
        self.assertFalse(inspect_recovery(backend.panorama, request, forged, export=backend.export)["can_resume"])
        owner = Path(output)
        pointer = owner / "checkpoints" / "checkpoint.json"
        existing = pointer.read_bytes()
        bad = json.loads(existing)
        bad["file"] = str(Path(launch["staging_directory"]) / "foreign.npz")
        pointer.write_text(json.dumps(bad), encoding="utf-8")
        self.assertFalse(inspect_recovery(backend.panorama, request, record, export=backend.export)["can_resume"])
        pointer.write_bytes(existing)
        original_request = Path(entry).read_bytes()
        request = resume_request(request, record)
        request, resumed, result = self._deliver(request)
        self.assertEqual(result["restored_index"], 1)
        self.assertNotEqual(resumed["staging_directory"], launch["staging_directory"])
        self.assertTrue(Path(launch["staging_directory"]).is_dir())
        self.assertEqual(Path(entry).read_bytes(), original_request)
        return request, resumed, result


class MeteorExportTest(ExportCase, unittest.TestCase):
    setUp = test_meteor_session.MeteorSessionTest.setUp
    _project = test_meteor_session.MeteorSessionTest._project
    _run = test_meteor_session.MeteorSessionTest._run
    _review = test_meteor_session.MeteorSessionTest._review

    def test_path_b_maps_manual_and_applied_automatic_and_guards_publication(self):
        original, reference, _ = self._project()
        rgba = tifffile.imread(reference)
        reference_digest = _digest(reference)
        self._run("meteor_detect")
        self.session.set_meteor_candidate_decisions("trail", "accepted")
        self.session.set_meteor_selection_parameters("trail", {"expansion_px": 3, "feather_px": 0})
        self._run("meteor_adopt")
        before = self.session.project
        original_signature = _digest(original)
        output = self.folder / "deliveries"
        output.mkdir()
        self.session.set_export_settings({"route": "B", "output_directory": str(output), "background": False})
        inspection = self._run("export_inspect")["inspection"]
        self.assertTrue(inspection["can_export"], inspection)
        self.assertEqual(inspection["enabled_count"], 2)
        preview = self._run("export_preview", {"view": "range"})
        self.assertEqual(preview["pixels"].shape, (384, 512, 4))
        request, launch, result = self._interrupt_and_resume(total=2)
        self.assertEqual([(item["feather_px"], item["expansion_px"]) for item in launch["_job"]["project"]["sources"]],
                         [(12, 0), (0, 3)])
        cancelled = self.session.collect_processing_result(request, launch, 0, True)
        cancelled_summary = self.session.apply_processing_result(request, cancelled)
        self.assertEqual(cancelled_summary["state"], "cancelled")
        self.assertIn(launch["staging_directory"], cancelled_summary["message"])
        self.assertFalse(Path(result["_target"]).exists())
        self.session.set_export_settings({"background": True})
        self.assertEqual(self.session.apply_processing_result(request, result)["state"], "stale")
        self.assertFalse(Path(result["_target"]).exists())
        self.session.set_export_settings({"background": False})
        self.assertEqual(self.session.apply_processing_result(request, result)["state"], "stale")
        request, _, result = self._deliver()
        occupied = Path(result["_target"])
        occupied.mkdir()
        sentinel = occupied / "keep.txt"
        sentinel.write_text("preserve", encoding="utf-8")
        self.assertEqual(self.session.apply_processing_result(request, result)["state"], "failed")
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "preserve")
        request, _, result = self._deliver()
        ready = Path(result["staging_directory"]) / "ready"
        unexpected = ready / "unexpected.txt"
        unexpected.write_text("private", encoding="utf-8")
        invalid = self.session.apply_processing_result(request, result)
        self.assertEqual(invalid["state"], "failed", invalid)
        self.assertIn(result["staging_directory"], invalid["message"])
        self.assertFalse(Path(result["_target"]).exists())
        unexpected.rename(ready.parent / unexpected.name)
        summary = self.session.apply_processing_result(request, result)
        self.assertEqual(summary["state"], "completed", summary)
        self.assertEqual(self.session.project, before)
        self.assertEqual(_digest(original), original_signature)
        files = {item["key"]: tifffile.imread(item["path"]) for item in summary["delivery"]["files"]}
        self.assertEqual(set(files), {"base", "meteors", "composite"})
        for image in files.values():
            self.assertEqual(image.shape, (384, 512, 4))
            self.assertEqual(image.dtype, np.uint16)
        np.testing.assert_array_equal(files["base"][:, :, 3], rgba[:, :, 3])
        self.assertTrue(np.any(files["meteors"][:, :, 3] > 0))
        self.assertFalse(np.array_equal(files["base"], files["composite"]))
        self.assertEqual(_digest(reference), reference_digest)
        model = Path(self.session.project["reference_astrometry"]["origin"])
        with model.open("a", encoding="utf-8") as stream:
            stream.write("\n")
        self.assertNotEqual(self.session.export_status["status"], "completed")
        self.assertFalse(self._run("export_inspect")["inspection"]["can_export"])

    def test_celestial_project_with_optional_ha_products(self):
        from meteor_align.project import signature
        from meteor_align.ha_adoption import reference_binding
        from meteorcraft_ui.application.ha import DEFAULT_SETTINGS
        from meteorcraft_ui.ui.ha_jobs import adopt_effect
        _, base, _ = self._project()
        signal = np.full((384, 512), 18000, np.uint16)
        ha = self.folder / "ha.tif"
        tifffile.imwrite(ha, signal)
        self.session.set_ha_state(dict(base=dict(kind="external", path=str(base), signature=signature(base)[1:]),
                                       layers=[dict(path=str(ha), signature=signature(ha)[1:],
                                                    mode="identity", model={"kind": "identity"}, status="ready")]))
        self.session.set_export_settings(dict(output_directory=str(self.folder), background=False, ha_aligned=True))
        record = self.session.project["meteorcraft_ui"]["selected_reference"]
        layers = self.session.project["meteorcraft_ui"]["ha"]["layers"]
        mask = self.folder / "sky.tif"
        tifffile.imwrite(mask, np.full(signal.shape, 255, np.uint8))
        options = dict(DEFAULT_SETTINGS, suppress_background=False, mask_path=str(mask))
        effect = adopt_effect(base, layers, options, None, reference_binding(record),
                              self.session.files_dir, "test", lambda: False)
        before = self._run("export_preview", {"view": "base"})["pixels"].copy()
        self.session.set_ha_adoption(effect)
        after = self._run("export_preview", {"view": "base"})["pixels"]
        self.assertGreater(int(after[0, 0, 0]), int(before[0, 0, 0]))
        np.testing.assert_array_equal(after[..., 1:], before[..., 1:])
        report = self._run("export_inspect")["inspection"]
        self.assertTrue(report["can_export"], report)
        result = self._run("export_run")
        products = {p["key"]: p for p in result["delivery"]["files"]}
        self.assertEqual(set(products), {"base", "meteors", "composite", "ha_aligned"})
        aligned = tifffile.imread(products["ha_aligned"]["path"])
        np.testing.assert_array_equal(aligned[..., 0], signal)
        enhanced = tifffile.imread(products["base"]["path"])
        self.assertGreater(int(enhanced[0, 0, 0]), int(enhanced[0, 0, 1]))

    def test_external_rgb_bottom_and_clip_decision_bound_to_selection(self):
        _, bottom, _ = self._project(
            external_rgb=True, offset=-90,
            polygons=[[[75, 100], [110, 100], [110, 110], [75, 110]]],
        )
        digest = _digest(bottom)
        output = self.folder / "deliveries"
        output.mkdir()
        self.session.set_export_settings({"route": "B", "output_directory": str(output), "background": False})
        request = self.session.create_processing_request("export_run")
        backend = self.session._backend.export
        report = backend._inspect(request, lambda: False)[0]
        self.assertFalse(report["can_export"], report)
        self.assertEqual([x["code"] for x in report["issues"]], ["clipped"], report)
        token = report["clipped_confirmation"]
        request["export_settings"]["clipped_confirmation"] = token
        report = backend._inspect(request, lambda: False)[0]
        self.assertTrue(report["can_export"], report)
        self.assertEqual(report["clipped_selections"], [["meteor-0001", 1]])
        changed = {**request, "snapshot": {**request["snapshot"], "sources": [
            {**request["snapshot"]["sources"][0], "polygons": [[[0, 100], [8, 100], [8, 110], [0, 110]]]}
        ]}}
        report = backend._inspect(changed, lambda: False)[0]
        self.assertFalse(report["can_export"], report)
        self.assertEqual([x["code"] for x in report["issues"]], ["outside"], report)
        launch = backend.run(request, lambda *args: None, lambda: False)
        self.assertEqual(launch["state"], "launch", launch)
        spec = launch["process"]
        child = subprocess.run([spec["program"], *spec["arguments"]], cwd=spec["working_directory"],
                               env={**os.environ, **spec["environment"]}, capture_output=True,
                               encoding="utf-8", errors="replace", timeout=100)
        self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
        result = backend.collect(request, launch, 0, False)
        self.assertEqual(result["state"], "completed", result)
        rename = Path.rename
        target = Path(result["_target"])

        def interrupt_after_publish(path, destination):
            rename(path, destination)
            raise InterruptedError("fixture exited immediately after publication")

        with patch.object(Path, "rename", interrupt_after_publish):
            with self.assertRaises(InterruptedError):
                backend.publish(request, result)
        owner = Path(launch["output"])
        self.assertTrue((owner / "publication-intent.json").is_file())
        self.assertFalse((owner / "published.json").exists())
        resumed = {**request, "recovery_output": owner.name}
        with self.assertRaisesRegex(ValueError, "已发布成品"):
            backend.inspect_recovery(resumed, lambda: False)
        base = tifffile.imread(target / "01_全景底图.tif")
        (target / "02_流星合并透明层.tif").rename(target / "moved.tif")
        with self.assertRaisesRegex(ValueError, "无法确认上次正式发布状态"):
            backend.inspect_recovery(resumed, lambda: False)
        self.assertEqual(base.dtype, np.uint16)
        self.assertTrue(np.all(base[:, :, 3] == 65535))
        self.assertEqual(_digest(bottom), digest)

    def test_advanced_sky_layer_and_mask_resume_without_base_or_composite(self):
        self._project()
        output = self.folder / "deliveries"
        output.mkdir()
        self.session.set_export_settings({"route": "B", "output_directory": str(output), "meteor_layer_only": True})
        report = self._run("export_inspect")["inspection"]
        self.assertTrue(report["can_export"], report)
        self.assertEqual([item["key"] for item in report["items"]], ["meteors", "mask"])
        request, launch, result = self._interrupt_and_resume(total=1)
        self.assertFalse(launch["_job"]["background"])
        delivered = self.session.apply_processing_result(request, result)
        self.assertEqual(delivered["state"], "completed", delivered)
        files = {item["key"]: Path(item["path"]) for item in delivered["delivery"]["files"]}
        self.assertEqual(set(files["mask"].parent.iterdir()), set(files.values()))
        alpha = tifffile.imread(files["meteors"])[:, :, 3]
        mask = tifffile.imread(files["mask"])
        self.assertEqual(mask.dtype, np.uint16)
        self.assertGreater(mask.max(), 0)
        np.testing.assert_array_equal(mask, alpha)
