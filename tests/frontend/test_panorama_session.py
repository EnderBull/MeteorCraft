"""Check that retired panorama requests cannot enter the session worker."""

import unittest

from meteorcraft_ui.application.session import ProjectError
import test_preparation_session


class PanoramaSessionTest(unittest.TestCase):
    setUp = test_preparation_session.PreparationSessionTest.setUp
    _open = test_preparation_session.PreparationSessionTest._open
    _photo = test_preparation_session.PreparationSessionTest._photo

    def test_changing_preview_preserves_the_adopted_frames_ownership(self):
        adopted = dict(flavor="desktop_stitch", image_signature=["old.tif", 55, 1],
                       stitch_geometry={"pto": ["old.pto", 33, 1]})
        prior = dict(adopted, preview_ownership=["old.npz", 77, 1], native_size=[9800, 9800])
        self._open(meteorcraft_ui={"selected_reference": adopted, "stitch_preview": prior})
        new = dict(prior, image_signature=["new.tif", 55, 1], preview_ownership=["new.npz", 77, 1])
        self.session.store_stitch_preview(new)
        self.session.save()
        self.session.close()
        self.session.open(self.path)
        metadata = self.session.project["meteorcraft_ui"]
        self.assertEqual(metadata["selected_reference"], prior)
        self.assertEqual(metadata["stitch_preview"], new)

    def test_old_panorama_evidence_does_not_restore_an_active_base(self):
        photo = self._photo("history")
        reference = self.directory / photo["path"]
        self._open(reference=str(reference),
                   last_panorama={"path": str(reference)},
                   meteorcraft_ui={"panorama_adoption": {"state": "completed", "image": str(reference)}})
        self.assertFalse(self.session.meteor_status["valid_base"])
        self.assertFalse(self.session.export_status["can_export"])
        self.session.save()
        self.session.close()
        self.session.open(self.path)
        self.assertFalse(self.session.meteor_status["valid_base"])

    def test_generated_and_external_targets_survive_switch_and_save_as(self):
        from meteorcraft_ui.application import reference_actions as targets
        from meteorcraft_ui.application.calibration_actions import capture
        from meteorcraft_ui.application.relative_tools import reference_for

        self._open()
        external = self.directory / self._photo("external")["path"]
        captured = capture(self.session)
        generated = targets.generated_image(self.session, captured, external.read_bytes())
        targets.apply(self.session, captured, generated)
        targets.apply(self.session, capture(self.session), targets.inspect_image(self.session, external))
        destination = self.directory / "copied.mcproj"
        self.session.save_as(destination)
        self.session.close()
        self.session.open(destination)
        self.assertEqual(reference_for(self.session.project), str(external))
        saved = self.session.project["meteorcraft_ui"]["generated_reference"]
        self.assertNotEqual(saved["image"], generated["image"])
        targets.apply(self.session, capture(self.session), saved)
        self.session.save()
        self.session.close()
        self.session.open(destination)
        restored = self.session.project["meteorcraft_ui"]["selected_reference"]
        self.assertEqual(reference_for(self.session.project), restored["image"])
        self.assertEqual(restored["image_signature"][1], saved["image_signature"][1])
        self.assertFalse(self.session.meteor_status["valid_base"])

    def test_rejects_retired_and_unknown_worker_kinds(self):
        self._open()
        for kind in ("prepare", "inspect", "preview", "detail", "repair", "adopt",
                     "accept_repair", "discard_repair", "undo_repair", "unknown"):
            with self.subTest(kind=kind):
                with self.assertRaises(ProjectError):
                    self.session.create_processing_request(kind)
                with self.assertRaises(ProjectError):
                    self.session.run_processing_request({"kind": kind})

    def test_rejects_unregistered_export_routes(self):
        self._open()
        for route in ("A", "unknown"):
            with self.subTest(route=route), self.assertRaises(ProjectError):
                self.session.set_export_settings({"route": route})
        request = self.session.create_processing_request("export_inspect")
        self.assertEqual(request["export_settings"]["route"], "B")
