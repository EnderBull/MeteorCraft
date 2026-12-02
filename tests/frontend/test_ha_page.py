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
from PyQt5.QtCore import QPoint, QPointF, Qt
from PyQt5.QtGui import QWheelEvent
from PyQt5.QtWidgets import QApplication

from meteor_align import ha_image
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.ha import HaPage
from meteorcraft_ui.ui.ha_strip import COVERAGE, STATUS, check_rect, thumbnail_key
from meteorcraft_ui.ui.ha_jobs import file_signature, manual_images, manual_region
from meteorcraft_ui.ui.ha_view import ManualPairsDialog


class HaPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.page = HaPage()
        self.page.resize(1100, 720)
        self.page.show()

    def tearDown(self):
        if self.page.busy:
            self.page.cancel()
            self._wait()
        self.page.close()
        self.page.deleteLater()
        self.app.processEvents()

    def _wait(self):
        timeout = monotonic() + 10
        while self.page.busy and monotonic() < timeout:
            QTest.qWait(10)
        self.assertFalse(self.page.busy, self.page.status.text())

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
            self.assertEqual(self.page.strip.count(), 0)

            with patch("meteorcraft_ui.ui.ha.QFileDialog.getOpenFileName", return_value=(str(base_path), "")):
                self.page.external_button.click()
                self._wait()
            self.assertIn("40 × 32", self.page.base_label.text())

            with patch("meteorcraft_ui.ui.ha.QFileDialog.getOpenFileNames",
                       return_value=([str(wrong), str(source), str(extra)], "")):
                self.page.add_button.click()
            self.page.identity_button.click()
            self.page.register_button.click()
            self._wait()
            strip = self.page.strip
            self.assertEqual(strip.item(0).data(STATUS), "处理失败")
            self.assertEqual(strip.item(1).data(STATUS), "已配准")
            self.assertEqual(strip.item(1).data(COVERAGE), "100.0%")
            self.assertEqual(len(self.page.image._coverage_paths), 2)
            outer, inner = [path.boundingRect() for path in self.page.image._coverage_paths]
            self.assertTrue(outer.contains(inner))
            self.assertGreater(outer.left(), 0)
            selected = self.page._selected_rows()
            strip.scrollToItem(strip.item(2))
            QTest.mouseClick(strip.viewport(), Qt.LeftButton, pos=check_rect(strip.visualItemRect(strip.item(2))).center())
            self.assertEqual(strip.item(2).checkState(), Qt.Unchecked)
            self.assertEqual(self.page._selected_rows(), selected)

            strip.clearSelection()
            strip.setCurrentRow(1)
            self.page.blink_button.click()
            self._wait()
            self.assertTrue(self.page._blink_timer.isActive())
            self.assertEqual(self.page._blink_bbox, (0, 0, 40, 32))
            self.assertFalse(self.page.image._coverage_paths)
            self.page.blink_button.click()
            self.assertFalse(self.page._blink_timer.isActive())
            self.assertEqual(len(self.page.image._coverage_paths), 1)

            self.page.sample_button.click()
            self.page.image.point_selected.emit(.2, .2)
            self.page.image.point_selected.emit(.8, .8)
            self.page.image.point_selected.emit(.8, .8)
            self.assertEqual(saved[-1]["layers"][1]["background_samples"], [[8, 6], [31, 25]])
            self.assertIsNone(saved[-1]["settings"]["region"])
            self.assertEqual(len(self.page.image._background_samples), 2)

            strip.setCurrentRow(2)
            self.assertFalse(self.page.image._background_samples)
            self.page.sample_button.click()
            self.page.image.point_selected.emit(.05, .1)
            self.assertIn("覆盖范围内", self.page.status.text())
            self.page.image.point_selected.emit(.4, .4)
            self.assertEqual(saved[-1]["layers"][2]["background_samples"], [[16, 12]])
            self.page.clear_samples_button.click()
            self.assertEqual(saved[-1]["layers"][2]["background_samples"], [])
            self.assertEqual(saved[-1]["layers"][1]["background_samples"], [[8, 6], [31, 25]])
            strip.setCurrentRow(1)

            self.page.region_button.click()
            self.page.image.point_selected.emit(0, 0)
            self.page.image.point_selected.emit(.5, .5)
            self.page.suppress_background.setChecked(False)
            with patch.object(ha_image, "preview_views", wraps=ha_image.preview_views) as preview:
                self.page.preview_button.click()
                self._wait()
                preview.assert_called_once()
                self.assertEqual(preview.call_args.kwargs["background_samples"], [[[8, 6], [31, 25]]])
            self.assertEqual(self.page.preview_status.text(), "合成效果预览")
            self.assertEqual(len(self.page.image._coverage_paths), 1)
            self.assertIsNotNone(self.page.image._crop_overlay)
            composite_preview = self.page._overview[0]
            self.page.image.zoom(2)
            self.page.image.centerOn(QPointF(26, 20))
            view_center = self.page.image.mapToScene(self.page.image.viewport().rect().center())
            view_transform = self.page.image.transform()

            with (patch.object(ha_image, "preview_views", wraps=ha_image.preview_views) as preview,
                  patch.object(ha_image, "preview_composite", wraps=ha_image.preview_composite) as single):
                self.page.preview_modes["base"].click()
                self.assertFalse(self.page.busy)
                self.assertTrue(self.page.preview_modes["base"].isChecked())
                self.assertIsNone(self.page.image._crop_overlay)
                self.page.preview_modes["composite"].click()
                self.assertIs(self.page._overview[0], composite_preview)
                self.page.preview_modes["emission"].click()
                self.assertFalse(self.page.busy)
                self.assertEqual(self.page.preview_status.text(), "仅看星云预览")
                cloud = self.page._overview[0].toImage().pixelColor(3, 3)
                self.assertGreater(cloud.red(), cloud.green())
                self.page.preview_button.click()
                self.assertFalse(self.page.busy)
                self.assertEqual(self.page.image.mapToScene(self.page.image.viewport().rect().center()), view_center)
                self.assertEqual(self.page.image.transform(), view_transform)
                preview.assert_not_called()
                single.assert_not_called()

            self.assertEqual(saved[-1]["settings"]["region"], [0, 0, 21, 17])

            with (patch("meteorcraft_ui.ui.ha.QFileDialog.getExistingDirectory", return_value=str(root)),
                  patch.object(ha_image, "export_composite", wraps=ha_image.export_composite) as export):
                self.page.export_layers_button.click()
                self._wait()
                self.page.export_composite_button.click()
                self._wait()
                self.assertNotIn("view", export.call_args.kwargs)
                self.assertEqual(export.call_args.kwargs["background_samples"], [[[8, 6], [31, 25]]])
            self.assertEqual(len(list(root.glob("*_Ha_对齐.tif"))), 2)
            aligned = tifffile.imread(saved[-1]["layers"][1]["output"])
            np.testing.assert_array_equal(aligned[:, :, 0], signal)
            np.testing.assert_array_equal(aligned[:, :, 1:3], 0)
            np.testing.assert_array_equal(aligned[:, :, 3], 65535)
            composite = tifffile.imread(saved[-1]["composite"])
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
            self.assertEqual(self.page.image._coverage_paths[0].boundingRect().width(), 1)
            self.assertEqual(strip.item(1).data(COVERAGE), "100.0%")
            self.assertEqual(strip.item(2).checkState(), Qt.Unchecked)
            self.assertFalse(self.page.suppress_background.isChecked())
            self.assertEqual(self.page._state["layers"][1]["background_samples"], [[8, 6], [31, 25]])
            self.assertTrue(self.page.export_composite_button.isEnabled())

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
                self.page.preview_modes["base"].click()
                self.assertFalse(self.page.busy)
                preview.assert_not_called()
                self.page.preview_modes["emission"].click()
                self._wait()
                self.assertEqual(preview.call_count, 1)
                self.page.strength.setValue(50)
                self.page.preview_button.click()
                self._wait()
                self.assertEqual(preview.call_count, 2)
                self.assertEqual(preview.call_args.kwargs["strength"], .5)

                tifffile.imwrite(mask, np.zeros((32, 40), np.uint16))
                self.page.preview_button.click()
                self._wait()
                self.assertEqual(preview.call_count, 3)
                self.assertEqual(self.page._overview[0].toImage().pixelColor(3, 3).red(), 0)

                tifffile.imwrite(source, np.zeros((32, 40), np.uint8))
                self.page.preview_modes["composite"].click()
                self._wait()
                self.assertEqual(self.page.preview_status.text(), "原底图预览")
                self.assertFalse(self.page.preview_modes["emission"].isEnabled())
                self.assertNotIn("composite", self.page._preview_cache)
                self.assertEqual(preview.call_count, 3)

                tifffile.imwrite(base, rgb.astype(np.uint8), photometric="rgb")
                self.page.preview_button.click()
                self.assertFalse(self.page._preview_cache)
                self.assertIn("重新选择", self.page.status.text())

    def test_filmstrip_scrolls_and_uses_the_same_emission_for_red_and_gray(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.page.set_context(root / "test.mcproj", {}, None)
            y, x = np.mgrid[:100, :160]
            signal = (1200 + 16000 * np.exp(-((x-100)/24)**2 - ((y-51)/15)**2)).astype(np.uint16)
            signal[12:14, 10:12] = 65535
            rgb = np.stack((signal, np.full_like(signal, 50000), np.full_like(signal, 32000)), axis=-1)
            paths = [root / f"panel-{i}.tif" for i in range(9)]
            for i, path in enumerate(paths):
                tifffile.imwrite(path, rgb if i == 1 else signal, photometric="rgb" if i == 1 else "minisblack")
            self.page._import_layers(paths)
            strip = self.page.strip
            keys = [thumbnail_key(strip.model().index(i, 0)) for i in (0, 1)]
            deadline = monotonic()+6
            while not all(strip.loader.get(k) for k in keys) and monotonic() < deadline:
                QTest.qWait(20)
            variants = [strip.loader.get(k) for k in keys]
            self.assertTrue(all(variants))
            normal, muted = (p.toImage() for p in variants[0])
            self.assertEqual(normal, variants[1][0].toImage())
            cloud = (round(normal.width()*.625), round(normal.height()*.51))
            red = normal.pixelColor(*cloud)
            dim = muted.pixelColor(*cloud)
            self.assertGreater(red.red(), red.green()+45)
            self.assertLess(dim.red()-dim.green(), (red.red()-red.green())*.2)
            self.assertLess(dim.value(), red.value()*.65)
            self.assertEqual(strip.visualItemRect(strip.item(8)).y(), strip.visualItemRect(strip.item(0)).y())
            bar = strip.horizontalScrollBar()
            bar.setValue(0)
            wheel = QWheelEvent(QPointF(20, 20), QPointF(20, 20), QPoint(), QPoint(0, -120),
                                Qt.NoButton, Qt.NoModifier, Qt.ScrollUpdate, False)
            QApplication.sendEvent(strip.viewport(), wheel)
            self.assertGreater(bar.value(), 0)
            strip.setCurrentRow(8)
            strip.scrollToItem(strip.item(8))
            QTest.keyClick(strip, Qt.Key_Space)
            self.assertFalse(self.page._state["layers"][8]["include"])
            self.page.set_context(None, {}, None)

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
