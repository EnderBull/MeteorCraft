"""Exercise the external fixed-canvas Hα workflow through the desktop page."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import tifffile
from PyQt5.QtTest import QTest
from PyQt5.QtCore import QPointF, Qt
from PyQt5.QtWidgets import QApplication, QHBoxLayout, QWidget

from meteor_align import ha_image
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.ha import HaPage
from meteorcraft_ui.ui.ha_jobs import file_signature, manual_images, manual_region
from meteorcraft_ui.ui.ha_view import ManualPairsDialog


class HaPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])
        from meteorcraft_ui.ui.theme import apply_theme
        apply_theme(cls.app)

    def setUp(self):
        self.page = HaPage()
        self.host = QWidget()
        layout = QHBoxLayout(self.host)
        layout.addWidget(self.page.stage, 1)
        self.page.inspector.setFixedWidth(280)
        layout.addWidget(self.page.inspector)
        self.host.resize(1100, 720)
        self.host.show()

    def test_three_purposes_and_ha_inspector_fit_both_workspace_sizes_and_themes(self):
        from PyQt5.QtWidgets import QScrollArea
        from meteorcraft_ui.ui.window import MainWindow
        from meteorcraft_ui.ui.theme import apply_theme
        from meteorcraft_ui.ui.import_dialog import ImportMaterialsDialog
        window = MainWindow()
        window.allow_close = True
        self.addCleanup(window.close)
        self.addCleanup(apply_theme, self.app, "dark")
        window.show_project("窄窗检查", "example.mcproj", False)
        window.show()
        # Offscreen Qt uses system captions; include the normal Windows caption buttons in the layout check.
        window._workspace_controls.show()
        dialog = ImportMaterialsDialog("ha", window)
        for mode in ("dark", "light"):
            apply_theme(self.app, mode)
            for width, height in ((720,550), (1280,800)):
                window.resize(width, height)
                window._navigate("materials")
                self.app.processEvents()
                self.assertEqual(window.width(), width)
                tabs = window._materials.purpose_buttons
                self.assertEqual(list(tabs), ["base", "ha", "meteor"])
                for tab in tabs.values():
                    self.assertTrue(window._materials.rect().contains(tab.mapTo(window._materials, tab.rect().center())))
                dialog.show()
                self.app.processEvents()
                self.assertLessEqual(dialog.width(), width)
                self.assertEqual(len({tile.width() for tile in dialog.choices.values()}), 1)
                dialog.hide()
                window._navigate("ha")
                self.app.processEvents()
                page = window._ha
                self.assertIs(window._stage_pages.currentWidget(), page.stage)
                self.assertIs(window._inspector_pages.currentWidget(), page.inspector)
                self.assertFalse(page.advanced_card.layout().itemAt(0).widget().isChecked())
                self.assertGreater(page.canvas_stack.width(), 150)
                self.assertEqual(list(page.preview_modes), ["emission", "composite"])
                self.assertFalse(page.stepper.isVisible())
                self.assertTrue(page.inspector.isAncestorOf(page.include_photo))
                self.assertFalse(page.identity_button.isVisible())
                self.assertFalse(page.zoom_bar.isVisible())
                window.activateWindow()
                self.app.processEvents()
                page.go_panorama.setFocus()
                QTest.keyClick(page.go_panorama, Qt.Key_F)
                self.assertTrue(page.expanded)
                self.assertFalse(window._inspector.isVisible())
                self.assertFalse(window._sidebar.isVisible())
                QTest.keyClick(page.go_panorama, Qt.Key_Escape)
                self.assertFalse(page.expanded)
                for stage in ("materials", "panorama", "ha", "meteors", "export"):
                    window._navigate(stage)
                    self.app.processEvents()
                    self.assertEqual(window._inspector.isVisible(), width >= 880)
                    if width < 880:
                        window._drawer_button.click()
                        self.app.processEvents()
                        self.assertFalse(window._stage_pages.isVisible())
                    else:
                        self.assertEqual(window._inspector.width(), round(width * .21))
                    inspector = window._inspector_pages.currentWidget()
                    self.assertTrue(inspector.isVisible())
                    if stage == "ha":
                        self.assertEqual(inspector.findChild(QScrollArea).horizontalScrollBar().maximum(), 0)
                        self.assertTrue(inspector.rect().contains(
                            page.panorama_button.mapTo(inspector, page.panorama_button.rect().topRight())))
                    save, save_as, drawer, undo, redo = window._header_actions
                    self.assertEqual(undo.isVisible(), width >= 820)
                    self.assertEqual(redo.isVisible(), width >= 820)
                    if width >= 820:
                        self.assertLess(undo.geometry().right(), redo.x())
                        self.assertLess(redo.geometry().right(), save_as.x())
                    self.assertLessEqual(save_as.geometry().right(), save.geometry().left())
                    self.assertLessEqual(save.geometry().right(), window._workspace_controls.geometry().left())
                    self.assertGreaterEqual(save_as.width(), save_as.fontMetrics().horizontalAdvance(save_as.text()))
                    if drawer.isVisible():
                        self.assertLess(drawer.geometry().right(), save_as.geometry().left())
                export = window._export
                if not export.inspector.isVisible():
                    window._drawer_button.click()
                    self.app.processEvents()
                export.set_context(dict(stitch_group=True, ha_available=True, ha_only=True, has_meteors=False,
                                        bits=16, percent=100, include_base=False))
                for choice in export.ha_choices.values():
                    self.assertTrue(choice.isVisible())
                    self.assertGreaterEqual(choice.width(), choice.sizeHint().width())
        dialog.close()

    def tearDown(self):
        if self.page.busy:
            self.page.cancel()
            self._wait()
        self.host.close()
        self.host.deleteLater()
        self.app.processEvents()

    def _wait(self):
        timeout = monotonic() + 10
        while self.page.busy and monotonic() < timeout:
            QTest.qWait(10)
        self.assertFalse(self.page.busy, self.page.activity_hint.text())

    def test_fixed_canvas_import_preview_and_exports(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "工程.mcproj"
            files = root / "workspace" / "files"
            files.mkdir(parents=True)
            base_path, wrong, source, extra = (root / f"{name}.tif" for name in ("底图", "尺寸不符", "已对齐", "局部覆盖"))
            base = np.full((32, 40, 3), (7000, 8000, 9000), np.uint16)
            signal = np.full((32, 40), 18000, np.uint16)
            tifffile.imwrite(base_path, base, photometric="rgb")
            tifffile.imwrite(wrong, signal[:20])
            tifffile.imwrite(source, signal)
            footprint = np.zeros((32, 40, 2), np.uint16)
            footprint[4:21, 11:31] = (10000, 65535)
            tifffile.imwrite(extra, footprint, photometric="minisblack", extrasamples=["unassalpha"])
            saved = []
            self.page.state_changed.connect(lambda state: saved.append(json.loads(json.dumps(state))))
            self.page.set_context(project, {"layers": 3, "settings": "无效"}, None, files_dir=files)
            self.assertIsNone(self.page._current_layer())

            base_binding = {"kind": "external", "path": str(base_path), "signature": file_signature(base_path)}
            self.page.set_context(project, {"base": base_binding}, None, files_dir=files)
            self.app.processEvents()
            self._wait()
            self.assertTrue(self.page.image.isVisible())
            self.assertTrue(self.page.base_label.isVisible())
            self.assertTrue(self.page.skip_button.isVisible())
            self.assertIn("40 × 32", self.page.base_label.text())

            with patch("meteorcraft_ui.ui.ha.QFileDialog.getOpenFileNames",
                       return_value=([str(wrong), str(source), str(extra)], "")):
                self.page.add_button.click()
            stepper = self.page.stepper
            self.page.preview_modes["emission"].click()
            self._wait()
            for i, path in enumerate((wrong, source, extra)):
                if i:
                    stepper.next.click()
                    self._wait()
                self.assertEqual(self.page._overview[1], "raw")
                self.assertEqual(stepper.filename.text(), path.name)
                self.page.identity_button.click()
                self._wait()
            self.page.register_button.click()
            self._wait()
            self.assertEqual(self.page._overview[1], "emission")
            self.assertTrue(stepper.isVisible())
            self.assertTrue(self.page.identity_button.isVisible())
            self.assertAlmostEqual(self.page.zoom_bar.geometry().center().x(),
                                   self.page.canvas_stack.geometry().center().x(), delta=2)
            self.assertEqual([row["status"] for row in self.page._state["layers"]], ["failed", "ready", "ready"])
            self.assertEqual(stepper.status.text(), "已配准")
            self.assertEqual(len(self.page.image._coverage_paths), 1)
            self.assertGreater(self.page.image._coverage_paths[0].boundingRect().left(), 0)
            self.page.include_photo.click()
            self.assertFalse(self.page._current_layer()["include"])
            stepper.previous.click()
            self._wait()
            self.assertIn("100.0%", self.page.detail_label.text())
            self.page.blink_button.click()
            self._wait()
            self.assertTrue(self.page._blink_timer.isActive())
            self.assertEqual(self.page._blink_bbox, (0, 0, 40, 32))
            self.assertFalse(self.page.image._coverage_paths)
            self.page.blink_button.click()
            self.assertFalse(self.page._blink_timer.isActive())
            self.assertEqual(len(self.page.image._coverage_paths), 1)

            self.page.advanced_card.layout().itemAt(0).widget().click()
            self.page.sample_button.click()
            self.page.image.point_selected.emit(.2, .2)
            self.page.image.point_selected.emit(.8, .8)
            self.page.image.point_selected.emit(.8, .8)
            self.assertEqual(saved[-1]["layers"][1]["background_samples"], [[8, 6], [31, 25]])
            self.assertIsNone(saved[-1]["settings"]["region"])
            self.assertEqual(len(self.page.image._background_samples), 2)

            stepper.next.click()
            self._wait()
            self.assertFalse(self.page.image._background_samples)
            self.page.sample_button.click()
            self.page.image.point_selected.emit(.05, .1)
            self.assertIn("覆盖范围内", self.page.activity_hint.text())
            self.page.image.point_selected.emit(.4, .4)
            self.assertEqual(saved[-1]["layers"][2]["background_samples"], [[16, 12]])
            self.page.clear_samples_button.click()
            self.assertEqual(saved[-1]["layers"][2]["background_samples"], [])
            self.assertEqual(saved[-1]["layers"][1]["background_samples"], [[8, 6], [31, 25]])
            stepper.previous.click()
            self._wait()

            self.page.preview_modes["composite"].click()
            self._wait()
            self.page.region_button.click()
            self.page.image.point_selected.emit(0, 0)
            self.page.image.point_selected.emit(.5, .5)
            self.page.suppress_background.setChecked(False)
            with patch.object(ha_image, "preview_views", wraps=ha_image.preview_views) as preview:
                self.page.preview_button.click()
                self._wait()
                preview.assert_called_once()
                self.assertEqual(preview.call_args.kwargs["background_samples"], [[[8, 6], [31, 25]]])
            self.assertEqual(self.page._overview[1], "composite")
            self.assertEqual(len(self.page.image._coverage_paths), 1)
            self.assertIsNotNone(self.page.image._crop_overlay)
            composite_preview = self.page._overview[0]
            self.page.image.original_pixels()
            self.page.image.zoom(2)
            self.page.image.centerOn(QPointF(26, 20))
            view_center = self.page.image.mapToScene(self.page.image.viewport().rect().center())
            view_transform = self.page.image.transform()

            with (patch.object(ha_image, "preview_views", wraps=ha_image.preview_views) as preview,
                  patch.object(ha_image, "preview_composite", wraps=ha_image.preview_composite) as single):
                self.page.image.setFocus()
                QTest.keyPress(self.page.image, Qt.Key_Space)
                self.assertFalse(self.page.busy)
                self.assertTrue(self.page.preview_modes["composite"].isChecked())
                self.assertTrue(self.page._comparing)
                self.assertEqual(self.page.image._pixmap.pixmap().cacheKey(), self.page._preview_cache["base"][1].cacheKey())
                self.assertIsNone(self.page.image._crop_overlay)
                QTest.keyRelease(self.page.image, Qt.Key_Space)
                self.assertEqual(self.page.image.mapToScene(self.page.image.viewport().rect().center()), view_center)
                self.assertEqual(self.page._overview[1], "composite")
                self.assertEqual(self.page.image._pixmap.pixmap().cacheKey(), composite_preview.cacheKey())
                self.assertIs(self.page._overview[0], composite_preview)
                self.page.preview_modes["emission"].click()
                self.assertFalse(self.page.busy)
                self.assertEqual(self.page._overview[1], "emission")
                cloud = self.page._overview[0].toImage().pixelColor(3, 3)
                self.assertGreater(cloud.red(), cloud.green())
                self.page.preview_button.click()
                self.assertFalse(self.page.busy)
                center = self.page.image.mapToScene(self.page.image.viewport().rect().center())
                self.assertAlmostEqual(center.x(), view_center.x(), delta=.5)
                self.assertAlmostEqual(center.y(), view_center.y(), delta=.5)
                self.assertEqual(self.page.image.transform(), view_transform)
                preview.assert_not_called()
                single.assert_not_called()

            self.page.image.setFocus()
            QTest.keyClick(self.page.image, Qt.Key_1)
            self.assertEqual(self.page.zoom_bar.scale.text(), "100%")
            self.page.zoom_bar.plus.click()
            self.assertEqual(self.page.zoom_bar.scale.text(), "120%")
            QTest.keyClick(self.page.image, Qt.Key_0)
            self.assertTrue(self.page.image._fit)
            self.assertEqual(saved[-1]["settings"]["region"], [0, 0, 21, 17])

            from meteorcraft_ui.backend.ha_output import compose, export_layers
            ready = self.page._ready_layers()
            rows = export_layers(base_path, ready, root, lambda: False, lambda text: None)
            with patch.object(ha_image, "export_composite", wraps=ha_image.export_composite) as export:
                composed = compose(base_path, [row for row in ready if row["include"]],
                                   self.page._state["settings"], lambda: False, root)
                self.assertNotIn("view", export.call_args.kwargs)
                self.assertEqual(export.call_args.kwargs["background_samples"], [[[8, 6], [31, 25]]])
            self.assertEqual(len(list(root.glob("*_Ha_对齐.tif"))), 2)
            aligned = tifffile.imread(rows[0]["output"])
            np.testing.assert_array_equal(aligned[:, :, 0], signal)
            np.testing.assert_array_equal(aligned[:, :, 1:3], 0)
            np.testing.assert_array_equal(aligned[:, :, 3], 65535)
            composite = tifffile.imread(composed)
            self.assertGreater(composite[2, 2, 0], base[2, 2, 0])
            np.testing.assert_array_equal(composite[20:, 25:], base[20:, 25:])
            np.testing.assert_array_equal(tifffile.imread(base_path), base)

            self.page.set_context(None, {}, None)
            saved[-1]["layers"][1]["coverage"].pop("outlines")
            self.page.hide()
            self.page.set_context(project, saved[-1], None, files_dir=files)
            self.app.processEvents()
            self.assertFalse(self.page.busy)
            self.assertIsNone(self.page._overview)
            self.page.show()
            self.app.processEvents()
            self._wait()
            self.assertIsNotNone(self.page._overview)
            self.page.preview_modes["emission"].click()
            self._wait()
            stepper.next.click()
            self._wait()
            self.assertEqual(self.page.image._coverage_paths[0].boundingRect().width(), 1)
            self.assertIn("100.0%", self.page.detail_label.text())
            self.assertFalse(self.page._state["layers"][2]["include"])
            self.assertFalse(self.page.suppress_background.isChecked())
            self.assertEqual(self.page._state["layers"][1]["background_samples"], [[8, 6], [31, 25]])
            self.assertTrue(self.page.go_export.isEnabled())

    def test_preview_cache_invalidates_for_changed_settings_and_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, source, mask = (root / f"{name}.tif" for name in ("base", "source", "mask"))
            signal = np.full((32, 40), 18000, np.uint16)
            rgb = np.full((32, 40, 3), (7000, 8000, 9000), np.uint16)
            tifffile.imwrite(base, rgb, photometric="rgb")
            tifffile.imwrite(source, signal)
            tifffile.imwrite(mask, np.full((32, 40), 255, np.uint8))
            state = {
                "base": {"kind": "external", "path": str(base), "signature": file_signature(base)},
                "layers": [{"path": str(source), "signature": file_signature(source), "mode": "identity",
                            "status": "ready", "model": {"kind": "identity"},
                            "coverage": {"ratio": 1, "bbox": [0, 0, 40, 32], "center": [20, 16]}}],
                "settings": {"suppress_background": False, "mask_path": str(mask)},
            }
            self.page.set_context(root / "test.mcproj", state, None)
            self.app.processEvents()
            self._wait()
            with patch.object(ha_image, "preview_views", wraps=ha_image.preview_views) as preview:
                self.assertTrue(self.page.preview_modes["composite"].isChecked())
                self.assertFalse(self.page.busy)
                preview.assert_not_called()
                self.page.preview_modes["emission"].click()
                self._wait()
                preview.assert_not_called()
                self.page.strength.setValue(50)
                self.page.preview_button.click()
                self._wait()
                self.assertEqual(preview.call_count, 1)
                self.assertEqual(preview.call_args.kwargs["strength"], .5)

                tifffile.imwrite(mask, np.zeros((32, 40), np.uint16))
                self.page.preview_button.click()
                self._wait()
                self.assertEqual(preview.call_count, 2)
                self.assertEqual(self.page._overview[0].toImage().pixelColor(3, 3).red(), 0)

                tifffile.imwrite(source, np.zeros((32, 40), np.uint8))
                self.page.preview_modes["composite"].click()
                self._wait()
                self.assertEqual(self.page._overview[1], "base")
                self.assertTrue(self.page.preview_modes["emission"].isEnabled())
                self.assertNotIn("composite", self.page._preview_cache)
                self.assertEqual(preview.call_count, 2)

                tifffile.imwrite(base, rgb.astype(np.uint8), photometric="rgb")
                self.page.preview_button.click()
                self.assertFalse(self.page._preview_cache)
                self.assertIn("重新选择", self.page.activity_hint.text())

    def test_stepper_shows_raw_photos_without_base_and_removes_only_current_photo(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.page.set_context(root / "test.mcproj", {}, None)
            gray, rgb = root / "gray.tif", root / "rgb.tif"
            tifffile.imwrite(gray, np.full((13, 21), 32768, np.uint16))
            tifffile.imwrite(rgb, np.full((9, 15, 3), (90, 60, 30), np.uint8), photometric="rgb")
            stage_height = self.page.canvas_stack.height()
            self.page._import_layers([gray, rgb])
            self.assertEqual(self.page.canvas_stack.height(), stage_height)
            self.assertTrue(self.page.preview_modes["emission"].isEnabled())
            self.page.preview_modes["emission"].click()
            self._wait()
            stepper = self.page.stepper
            self.assertTrue(stepper.isVisible())
            self.assertEqual(stepper.position.text(), "1 / 2")
            self.assertEqual(stepper.status.text(), "待配准")
            image = self.page.image._pixmap.pixmap().toImage()
            self.assertEqual((image.width(), image.height()), (21, 13))
            self.assertEqual(image.pixelColor(3, 2).red(), 128)
            stepper.next.click()
            self._wait()
            self.assertEqual(stepper.filename.text(), rgb.name)
            self.assertEqual(stepper.position.text(), "2 / 2")
            self.assertFalse(stepper.next.isEnabled())
            image = self.page.image._pixmap.pixmap().toImage()
            self.assertEqual((image.width(), image.height()), (15, 9))
            self.assertGreater(image.pixelColor(3, 2).red(), image.pixelColor(3, 2).blue())
            self.page.include_photo.click()
            self.assertFalse(self.page._current_layer()["include"])
            self.page.remove_button.click()
            self._wait()
            self.assertEqual(stepper.filename.text(), gray.name)
            self.assertTrue(self.page.include_photo.isChecked())
            self.page.remove_button.click()
            self.assertFalse(stepper.isVisible())
            self.assertTrue(self.page.empty_canvas.isVisible())
            self.assertEqual(self.page.canvas_stack.height(), stage_height)

    def test_manual_point_is_taken_from_native_pixel_crop(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, source = root / "base.tif", root / "source.tif"
            signal = np.arange(260 * 310, dtype=np.uint16).reshape(260, 310)
            tifffile.imwrite(base, np.repeat(signal[..., None], 3, axis=2), photometric="rgb")
            tifffile.imwrite(source, signal)
            layer = {"path": str(source), "signature": file_signature(source)}
            path, *images = manual_images(base, layer, lambda: False)

            def read_region(kind, point, cancelled):
                return manual_region(path, layer, kind, point, cancelled)

            dialog = ManualPairsDialog(self.page, *images, [], read_region)
            dialog.show()
            try:
                def choose(view, x, y):
                    view.point_selected.emit(x, y)
                    timeout = monotonic() + 5
                    while dialog._job is not None and monotonic() < timeout:
                        QTest.qWait(10)
                    self.assertIsNotNone(view.region, dialog.instructions.text())
                    view.point_selected.emit(0, 0)

                choose(dialog.source, .9, .8)
                choose(dialog.target, .8, .9)
                self.assertEqual(dialog.pairs, [{"source": [118., 68.], "target": [118., 68.]}])
                self.assertFalse(dialog.apply.isEnabled())
            finally:
                dialog.reject()
                dialog.deleteLater()
                self.app.processEvents()
