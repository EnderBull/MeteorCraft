"""Exercise the interruptible workspace decorations through their real Qt entry points."""

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import QCoreApplication, QEvent, Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.home_motion import HomeBrand
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.widgets import HomeTile
from meteorcraft_ui.ui.window import MainWindow


class ShellMotionTests(unittest.TestCase):
    def test_first_home_interruptible_navigation_and_static_mode(self):
        prepare_qt()
        app = QApplication.instance() or QApplication([])
        preference = app.property("meteorcraftReducedMotion")
        app.setProperty("meteorcraftReducedMotion", False)
        apply_theme(app)
        self.addCleanup(app.setProperty, "meteorcraftReducedMotion", preference)
        with patch.object(HomeBrand, "_seen", False):
            window = MainWindow()
            window.allow_close = True
            try:
                window.show()
                brand = window._home.findChild(HomeBrand)
                self.assertEqual(len(brand._layers), 5)
                self.assertTrue(all(layer.isValid() for layer in brand._layers))
                card = window._home.findChildren(HomeTile)[0]
                hit_area = card.geometry()
                QTest.mouseMove(card, card.rect().center())
                QTest.mousePress(card, Qt.LeftButton)
                self.assertTrue(card.isDown())
                QTest.mouseRelease(card, Qt.LeftButton)
                self.assertEqual(card.geometry(), hit_area)
                window.show_project("测试", "shell-test.mcproj", True)
                self.assertFalse(brand._layers)
                marker = window._nav_marker
                start = marker.y()
                window._nav_buttons["panorama"].click()
                QTest.qWait(32)
                self.assertGreater(marker.y(), start)
                self.assertGreater(marker.position.velocity, 0)
                window._nav_buttons["materials"].click()
                self.assertEqual(window.current_page, "materials")
                self.assertEqual(marker.position.target, start)
                self.assertGreaterEqual(marker.y(), start)
                window._nav_buttons["settings"].click()
                self.assertTrue(marker._old.isVisible())
                window.resize(760, 600)
                window._nav_buttons["export"].click()
                window._drawer_button.click()
                self.assertTrue(window._inspector.isVisible())
                self.assertFalse(window._stage_pages.isVisible())
                window._drawer_button.click()
                self.assertTrue(window._stage_pages.isVisible())
                self.assertFalse(window._inspector.isVisible())
                window._export.toggle_canvas()
                self.assertFalse(window._sidebar.isVisible())
                window._escape_workspace()
                self.assertTrue(window._sidebar.isVisible())
                window.set_save_state(False, "12:34", confirmed_change=True)
                self.assertIn("12:34", window._save_state.text())
                self.assertEqual(window._save_state._dot.target, 0)
                window.show_error("验证错误")
                self.assertTrue(window._error_stripe.isVisible())
                window.show_home()
                self.assertFalse(brand._layers)
                app.setProperty("meteorcraftReducedMotion", True)
                window.show_project("测试", "shell-test.mcproj", False)
                window._nav_buttons["ha"].click()
                self.assertEqual(marker.y(), marker.position.target)
                self.assertFalse(marker._old.isVisible())
                self.assertFalse(marker.position._timer.isActive())
                window._drawer_button.click()
                self.assertIsNone(window._drawer_cue._effect)
            finally:
                window.close()
                window.deleteLater()
                QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
