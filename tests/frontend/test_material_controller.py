"""Real TIFF import lifecycle and async task ownership at the GUI boundary."""
import hashlib
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import tifffile
from PyQt5 import QtCore, QtWidgets

from tests.frontend.package_fixture import read_project
from meteorcraft_ui.app import ProjectController
from meteorcraft_ui.application.session import ProjectSession
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.window import MainWindow

ROOT = Path(__file__).resolve().parents[2]


class MaterialControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        apply_theme(cls.app)
        cls.cache = Path(os.environ.get("METEORCRAFT_TEST_CACHE_ROOT", ROOT / ".cache" / "materials-tests"))
        cls.cache.mkdir(parents=True, exist_ok=True)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="import-gui-", dir=self.cache)
        self.folder = Path(self.temp.name)
        isolation = patch.dict(os.environ, {"METEOR_CONFIG_HOME": str(self.folder / "config"),
                                          "METEOR_CACHE_ROOT": str(self.folder / "cache")})
        isolation.start()
        self.addCleanup(isolation.stop)
        self.session = ProjectSession(ROOT)
        self.session.create("素材验证", self.folder)
        self.window = MainWindow()
        self.controller = ProjectController(self.session, self.window)
        self.controller._refresh()
        self.window.show()
        self.app.processEvents()

    def tearDown(self):
        self.controller.cancel_import()
        self.wait_until(lambda: self.controller._import_thread is None
                        and self.controller._preview_thread is None)
        self.window.allow_close = True
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()
        self.session.close()
        self.temp.cleanup()

    def wait_until(self, condition, seconds=15):
        deadline = time.monotonic() + seconds
        while not condition() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.005)
        self.app.processEvents()
        self.assertTrue(condition(), "background task did not finish")

    def photo(self, name, depth):
        path = self.folder / name
        pixels = np.arange(48 * 72 * 3, dtype=np.uint16).reshape(48, 72, 3)
        tifffile.imwrite(path, pixels.astype(np.uint8 if depth == 8 else np.uint16), photometric="rgb")
        return path

    def test_import_share_save_reopen_and_originals_unchanged(self):
        photos = [self.photo("八位.tif", 8), self.photo("十六位.tiff", 16)]
        # Classification review has separate coverage in smoke_preparation.
        review = patch.object(self.controller.processing.flow, "_review", return_value=False)
        review.start()
        self.addCleanup(review.stop)
        hashes = [hashlib.sha256(p.read_bytes()).digest() for p in photos]
        bad = self.folder / "坏图.tif"
        bad.write_bytes(b"not a TIFF")
        with patch.object(self.controller, "_show_import_issues") as report:
            self.assertTrue(self.controller.import_materials([*photos, bad], "base"))
            self.assertFalse(self.controller.save())
            self.controller.request_close()
            self.assertFalse(self.window.allow_close)
            self.wait_until(lambda: not self.controller.busy and self.controller._preview_thread is None)
            report.assert_called_once()
        sources = self.session.project["sources"]
        self.assertEqual(2, len(sources))
        self.assertTrue(all(not s.get("classification_suggestion") for s in sources))
        self.assertEqual({8, 16}, {s["bit_depth"] for s in sources})
        self.assertTrue(self.session.dirty)
        self.assertTrue(self.controller.import_materials([photos[0]], "meteor"))
        self.wait_until(lambda: not self.controller.busy and self.controller._preview_thread is None)
        sources = self.session.project["sources"]
        shared = next(s for s in sources if s["usage"] == "both")
        self.controller.set_material_enabled(shared["id"], "base", False)
        self.wait_until(lambda: self.controller._preview_thread is None)
        self.assertTrue(self.controller.save())
        project_path = self.session.path
        payload = read_project(project_path)
        self.assertEqual(2, len(payload["sources"]))
        self.controller.return_home()
        self.assertIsNone(self.session.path)
        self.assertTrue(self.controller.open_project(project_path))
        self.wait_until(lambda: self.controller._preview_thread is None)
        shared = next(s for s in self.session.project["sources"] if s["usage"] == "both")
        self.assertFalse(shared["base_enabled"])
        self.assertTrue(shared["meteor_enabled"])
        self.assertEqual(hashes, [hashlib.sha256(p.read_bytes()).digest() for p in photos])
        self.window.grab().save(str(self.cache / "materials-1280.png"))

    def test_cancel_waits_for_worker_and_drops_partial_result(self):
        started = threading.Event()
        release = threading.Event()
        original = self.session.project

        def scan(paths, progress, cancelled):
            started.set()
            progress(0, 1, "正在检查")
            release.wait(5)
            return {"items": [], "issues": [], "cancelled": cancelled()}

        with patch.object(self.session, "scan_materials", side_effect=scan):
            self.controller.import_materials(["unused.tif"], "base")
            self.wait_until(started.is_set)
            self.controller.cancel_import()
            self.controller.return_home()
            self.assertIsNotNone(self.session.path)
            self.assertTrue(self.controller.busy)
            release.set()
            self.wait_until(lambda: not self.controller.busy)
        self.assertEqual(original, self.session.project)
        self.assertTrue(self.session.dirty)
        self.assertEqual(self.controller.tasks.store.records()[0]["state"], "cancelled")
        self.assertTrue(self.controller.save())
        self.controller._show_import_issues([{"path": "invalid.tif", "reason": "无法读取"}])
        self.controller.return_home()
        self.assertIsNone(self.controller._import_report)

    def test_preview_only_publishes_latest_selection(self):
        paths = [self.photo("A.tif", 8), self.photo("B.tif", 16)]
        scan = self.session.scan_materials(paths)
        self.session.apply_material_import(scan, "base", self.session.material_token)
        sources = self.session.project["sources"]
        started = threading.Event()
        release = threading.Event()
        calls = []

        def preview(path):
            calls.append(path)
            if len(calls) == 1:
                started.set()
                release.wait(5)
            return np.zeros((8, 12, 3), dtype=np.uint8)

        with patch.object(self.session, "read_material_preview", side_effect=preview), \
                patch.object(self.window, "set_material_preview") as publish:
            self.controller.request_material_preview(sources[0]["id"])
            self.wait_until(started.is_set)
            self.controller.request_material_preview(sources[1]["id"])
            release.set()
            self.wait_until(lambda: self.controller._preview_thread is None)
            publish.assert_called_once()
            self.assertEqual(sources[1]["id"], publish.call_args.args[0])
        self.assertEqual(2, len(calls))


if __name__ == "__main__":
    unittest.main()
