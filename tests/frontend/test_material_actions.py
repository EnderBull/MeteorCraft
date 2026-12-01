"""Exercise material changes and the independent project copy on real small TIFFs."""

import hashlib
from pathlib import Path
import unittest

from tests.frontend.package_fixture import read_project, write_project
from meteorcraft_ui.application.session import ProjectError
from meteorcraft_ui.application.tasks import TaskStore
import test_material_controller
import test_material_session
import test_meteor_session


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class MaterialChanges(unittest.TestCase):
    setUp = test_material_session.MaterialSessionTest.setUp
    write_rgb = test_material_session.MaterialSessionTest.write_rgb

    def import_photos(self, paths, purpose):
        self.session.apply_material_import(
            self.session.scan_materials(paths), purpose, self.session.material_token,
        )

    def test_batch_remove_only_current_use_preserving_files_and_manual_region(self):
        shared, base, meteor = (self.write_rgb(name + ".tif") for name in ("shared", "base", "meteor"))
        self.session.create("Original", self.directory)
        self.import_photos([shared, base], "base")
        self.import_photos([shared, meteor], "meteor")
        points = [[1, 1], [8, 1], [7, 6]]
        self.session.apply_manual_edit(self.session.create_manual_edit("shared"), [points])
        raw = {p: digest(p) for p in (shared, base, meteor)}
        with self.assertRaises(ProjectError):
            self.session.remove_from_material_purpose(["base", "meteor"], "base")
        self.assertEqual(3, len(self.session.project["sources"]))
        self.session.remove_from_material_purpose(["base", "shared"], "base")
        self.session.save()
        path = self.session.path
        self.session.close()
        self.session.open(path)
        first, second = self.session.project["sources"]
        self.assertEqual(("shared", "meteor", False, True, [points]),
                         (first["id"], first["usage"], first["base_enabled"], first["meteor_enabled"], first["polygons"]))
        self.assertEqual("meteor", second["id"])
        self.assertEqual(raw, {p: digest(p) for p in raw})

    def test_relink_after_move_checks_duplicate_geometry_and_rebinds_manual_region(self):
        path = self.write_rgb("original.tif")
        duplicate = self.write_rgb("other.tif")
        wrong = self.write_rgb("wrong.tif", size=(7, 10))
        self.session.create("Original", self.directory)
        self.import_photos([path, duplicate], "meteor")
        self.session.apply_manual_edit(self.session.create_manual_edit("original"), [[[1, 1], [8, 1], [7, 6]]])
        self.session.save()
        current = self.session.path
        self.session.close()
        saved = read_project(current)
        saved["sources"][0]["astrometry"] = {"report": {"size": [12, 9]}}
        saved["sources"][0]["last_catalog_solve"] = {"state": "completed"}
        write_project(current, saved)
        self.session.open(current)
        target = self.directory / "moved.tif"
        path.rename(target)
        original_hash = digest(target)
        for rejected in (duplicate, wrong):
            with self.assertRaises(ProjectError):
                self.session.relink_material("original", rejected)
            self.assertFalse(self.session.dirty)
        self.assertTrue(self.session.relink_material("original", target))
        row = self.session.project["sources"][0]
        self.assertEqual(str(target), row["path"])
        self.assertNotIn("astrometry", row)
        self.assertNotIn("last_catalog_solve", row)
        self.assertEqual(self.session._backend.signature(target), row["manual_selection_signature"])
        self.session.save()
        self.session.close()
        self.session.open(current)
        self.assertEqual(1, self.session.manual_selection_status("original")["count"])
        self.assertEqual(original_hash, digest(target))


class ProjectSaveAs(unittest.TestCase):
    setUp = test_meteor_session.MeteorSessionTest.setUp
    _project = test_meteor_session.MeteorSessionTest._project

    def test_copy_keeps_external_reference_and_independent_project_history(self):
        source, reference, _ = self._project()
        original, token = self.session.path, self.session.material_token
        model = Path(self.session.project["reference_astrometry"]["origin"])
        hashes = {path: digest(path) for path in (original, source, reference, model)}
        task_store = TaskStore(self.session.files_dir, self.session.mark_files_changed)
        task_id = task_store.begin("import")
        task_store.finish(task_id, {"state": "completed"})
        self.session.set_last_page("meteors")
        destination = self.folder / "elsewhere"
        destination.mkdir()
        target = destination / "copy.mcproj"
        target.write_bytes(b"existing project")
        with self.assertRaises(ProjectError):
            self.session.save_as(target)
        self.assertIs(token, self.session.material_token)
        self.assertEqual(target.read_bytes(), b"existing project")
        target.unlink()
        retirement = self.session.save_as(target)
        self.assertEqual(str(original), retirement["source_path"])
        self.assertIsNot(token, self.session.material_token)
        self.assertEqual("meteors", self.session.last_page)
        self.assertFalse(self.session.dirty)
        self.assertEqual(task_id, TaskStore(self.session.files_dir).records()[0]["id"])
        self.assertFalse(target.with_name("copy_files").exists())
        for path in (target, original):
            self.session.close()
            self.session.open(path)
            task_ids = [row["id"] for row in TaskStore(self.session.files_dir).records()]
            self.assertEqual(task_ids, [task_id] if path == target else [])
            self.assertTrue(self.session.meteor_status["valid_base"])
            self.assertEqual(str(reference), self.session.project["reference"])
            self.assertEqual(str(source), self.session.project["sources"][0]["path"])
        self.assertEqual(hashes, {path: digest(path) for path in hashes})

    def test_copy_rejects_ready_meteor_review_if_its_photo_changes_mid_copy(self):
        from unittest.mock import patch

        from contextlib import contextmanager
        from meteorcraft_ui.application import session as session_module
        from meteorcraft_ui.application.meteors import review_binding

        source, _, _ = self._project()
        original = self.session.path
        document = read_project(original)
        document["meteorcraft_ui"]["meteor_review"] = {
            "version": 1, "status": "ready", "binding": review_binding(self.session.project, self.session._backend),
            "frames": {"trail": {"status": "candidates", "expansion_px": 20, "feather_px": 12, "candidates": [
                {"id": "candidate", "polygon": [[2, 2], [12, 3], [9, 7]], "status": "pending", "applied": False},
            ]}},
        }
        self.session.close()
        write_project(original, document)
        self.session.open(original)
        original_hash = digest(original)
        token = self.session.material_token
        self.assertEqual("ready", self.session.project["meteorcraft_ui"]["meteor_review"]["status"])
        destination = self.folder / "copy.mcproj"
        stage = session_module.stage_package

        @contextmanager
        def replace_photo_after_copy(path, document, files_dir):
            with stage(path, document, files_dir) as staged:
                with source.open("ab") as stream:
                    stream.write(b"edited during copy")
                yield staged

        with patch.object(session_module, "stage_package", replace_photo_after_copy):
            with self.assertRaisesRegex(ProjectError, "原工程流星候选的输入文件已变化"):
                self.session.save_as(destination)
        self.assertFalse(destination.exists())
        self.assertFalse(destination.with_name("copy_files").exists())
        self.assertIs(token, self.session.material_token)
        self.assertEqual(original_hash, digest(original))
        metadata = self.session.project["meteorcraft_ui"]
        self.assertTrue(self.session.meteor_status["valid_base"])
        self.assertEqual("stale", metadata["meteor_review"]["status"])


class MaterialActionsUI(unittest.TestCase):
    setUpClass = classmethod(test_material_controller.MaterialControllerTests.setUpClass.__func__)
    setUp = test_material_controller.MaterialControllerTests.setUp
    tearDown = test_material_controller.MaterialControllerTests.tearDown
    wait_until = test_material_controller.MaterialControllerTests.wait_until
    photo = test_material_controller.MaterialControllerTests.photo

    def test_visible_rows_load_and_batch_confirmation_controls_project_edit(self):
        from PyQt5 import QtCore, QtWidgets
        from unittest.mock import patch

        photos = [self.photo(name + ".tif", 8) for name in ("first", "second", "third")]
        self.session.apply_material_import(self.session.scan_materials(photos), "base", self.session.material_token)
        self.controller._refresh()
        page = self.window._materials
        self.wait_until(lambda: all(page.model.thumbnail_known(row) for row in page.model.rows))
        for row in range(len(photos)):
            pixmap = page.model.index(row, page.model.THUMBNAIL).data(QtCore.Qt.DecorationRole)
            self.assertGreater(pixmap.width(), 20)
        page.table.selectAll()
        self.controller._refresh()
        self.assertEqual(["first", "second", "third"], page.selected_material_ids())
        self.assertFalse(page.relink_material_action.isEnabled())
        with patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.No):
            page.remove_materials_action.trigger()
        self.assertEqual(3, len(self.session.project["sources"]))
        with patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes):
            page.remove_materials_action.trigger()
        self.assertFalse(self.session.project["sources"])
        self.assertTrue(all(photo.exists() for photo in photos))

    def test_tall_view_loads_thumbnails_beyond_the_first_24_rows(self):
        from PyQt5 import QtCore

        photos = [self.photo(f"photo-{row:02}.tif", 8) for row in range(29)]
        self.session.apply_material_import(self.session.scan_materials(photos), "base", self.session.material_token)
        self.controller._refresh()
        self.app.processEvents()
        page = self.window._materials
        first_visible = page.table.rowAt(page.table.viewport().height() - 1)
        self.assertGreaterEqual(first_visible, 0)
        self.assertLess(first_visible, 24)
        self.wait_until(lambda: page.model.thumbnail_known(page.model.rows[first_visible]))
        self.assertFalse(page.model.thumbnail_known(page.model.rows[25]))

        self.window.resize(1280, 1550)
        self.app.processEvents()
        self.assertGreaterEqual(page.table.viewport().height(), page.table.rowHeight(0) * len(photos))
        self.assertEqual(0, page.table.rowAt(0))
        self.wait_until(lambda: all(page.model.thumbnail_known(row) for row in page.model.rows))
        pixmap = page.model.index(len(photos) - 1, page.model.THUMBNAIL).data(QtCore.Qt.DecorationRole)
        self.assertGreater(pixmap.width(), 20)


if __name__ == "__main__":
    unittest.main()
