"""One small real-backend GUI lifecycle and its loss-prevention boundaries."""
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtWidgets

from tests.frontend.package_fixture import read_project
from meteorcraft_ui.app import ProjectController
from meteorcraft_ui.application.session import ProjectError, ProjectSession
from meteorcraft_ui.ui.dialogs import NewProjectDialog, UnsavedChangesDialog
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.window import MainWindow
from meteorcraft_ui.qt_runtime import prepare_qt


ROOT = Path(__file__).resolve().parents[2]


class LifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        apply_theme(cls.app)
        cls.cache = Path(os.environ.get("METEORCRAFT_TEST_CACHE_ROOT", ROOT / ".cache" / "entry-migration"))
        cls.cache.mkdir(parents=True, exist_ok=True)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="lifecycle-", dir=self.cache)
        self.folder = Path(self.temp.name)
        self.session = ProjectSession(ROOT)
        self.window = MainWindow()
        self.controller = ProjectController(self.session, self.window)
        self.window.resize(1280, 800)
        self.window.show()
        self.app.processEvents()

    def tearDown(self):
        self.session.close()
        self.window.allow_close = True
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()
        self.temp.cleanup()

    def _create(self):
        def submit():
            dialog = QtWidgets.QApplication.activeModalWidget()
            if isinstance(dialog, NewProjectDialog):
                dialog.name_edit.setText("闭环验证")
                dialog.directory_edit.setText(str(self.folder))
                dialog.create_requested.emit("闭环验证", str(self.folder))
                if dialog.result() != QtWidgets.QDialog.Accepted:
                    dialog.reject()
        QtCore.QTimer.singleShot(0, submit)
        self.controller.new_project()
        self.assertIsNotNone(self.session.path)
        return self.session.path

    def _answer(self, text):
        def answer():
            box = QtWidgets.QApplication.activeModalWidget()
            if isinstance(box, UnsavedChangesDialog):
                for button in box.findChildren(QtWidgets.QPushButton):
                    if button.text() == text:
                        button.click()
                        return
                box.reject()
        QtCore.QTimer.singleShot(0, answer)

    def test_create_save_return_and_reopen(self):
        self.window.grab().save(str(self.cache / "home-1280.png"))
        path = self._create()
        self.assertTrue(path.is_file())
        self.assertEqual(path.suffix, ".mcproj")
        self.assertFalse(path.with_name(path.stem + "_files").exists())
        for page in ("panorama", "meteors", "ha", "export", "settings", "materials"):
            self.window.show_project(self.session.name, str(path), self.session.dirty, page=page)
            self.window.page_requested.emit(page)
            self.app.processEvents()
            self.assertEqual(self.session.last_page, page)
        self.window.page_requested.emit("settings")
        self.assertTrue(self.session.dirty)
        # Entering export now starts a real asynchronous preflight. Saving is
        # deliberately blocked until that worker and its queued callbacks exit.
        deadline = time.monotonic() + 10
        while self.controller.busy or self.controller.exports.pending:
            self.assertLess(time.monotonic(), deadline, "export preflight did not finish")
            loop = QtCore.QEventLoop()
            QtCore.QTimer.singleShot(10, loop.quit)
            loop.exec_()
        self.window.save_requested.emit()
        self.assertFalse(self.session.dirty)
        payload = read_project(path)
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["meteorcraft_ui"]["last_page"], "settings")
        self.controller.return_home()
        self.assertIsNone(self.session.path)
        self.assertTrue(self.controller.open_project(path))
        self.assertEqual(self.window.current_page, "settings")
        self.window.grab().save(str(self.cache / "workspace-1280.png"))

    def test_cancel_and_failed_save_keep_project(self):
        path = self._create()
        self.window.page_requested.emit("settings")
        self._answer("取消")
        self.controller.return_home()
        self.assertEqual(self.session.path, path)
        self.assertTrue(self.session.dirty)
        self._answer("保存并继续")
        with patch.object(self.session, "save", side_effect=ProjectError("模拟磁盘写入失败")):
            self.controller.return_home()
        self.assertEqual(self.session.path, path)
        self.assertTrue(self.session.dirty)
        self.assertEqual(read_project(path)["meteorcraft_ui"]["last_page"], "materials")

    def test_invalid_open_preserves_session_and_busy_exit_is_blocked(self):
        path = self._create()
        bad = self.folder / "damaged.mcproj"
        bad.write_text("not a project", encoding="utf-8")
        self.assertFalse(self.controller.open_project(bad))
        self.assertEqual(self.session.path, path)
        self.controller.busy = True
        self.controller.request_close()
        self.assertFalse(self.window.allow_close)
        self.assertEqual(self.session.path, path)

    def test_window_close_releases_session_on_first_request(self):
        self._create()
        self.window.close()
        self.app.processEvents()
        self.assertFalse(self.window.isVisible())
        self.assertIsNone(self.session.path)


if __name__ == "__main__":
    unittest.main()
