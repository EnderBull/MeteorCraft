"""Exercise the ripple through actual button input and sample its painted wave."""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import QPoint, Qt
from PyQt5.QtTest import QSignalSpy, QTest
from PyQt5.QtWidgets import QApplication, QPushButton, QVBoxLayout, QWidget

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.frameless import CaptionButton
from meteorcraft_ui.ui.materials import detail_group
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.widgets import HomeTile, NavigationButton


class PressRippleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.addCleanup(self.app.setProperty, "meteorcraftReducedMotion",
                        self.app.property("meteorcraftReducedMotion"))
        self.addCleanup(apply_theme, self.app, self.app.property("meteorcraftTheme") or "dark")
        self.app.setProperty("meteorcraftReducedMotion", False)
        self.host = QWidget()
        self.layout = QVBoxLayout(self.host)
        self.addCleanup(self.host.close)

    def test_off_center_wave_restarts_and_releases_in_both_themes(self):
        button = QPushButton("Test")
        button.setFixedSize(200, 40)
        self.layout.addWidget(button)
        self.host.show()
        clicked = QSignalSpy(button.clicked)
        for mode in ("dark", "light"):
            with self.subTest(mode=mode):
                apply_theme(self.app, mode)
                pos = QPoint(19, 24)
                QTest.mousePress(button, Qt.LeftButton, pos=pos)
                wave = button._press_ripple
                wave.grow.pause()
                wave.grow.setCurrentTime(45)
                self.assertEqual(wave.origin.toPoint(), pos)
                early = wave.grab().toImage()
                self.assertGreater(early.pixelColor(pos).alpha(), 0)
                self.assertEqual(early.pixelColor(145, 24).alpha(), 0)
                wave.grow.setCurrentTime(245)
                self.assertGreater(wave.grab().toImage().pixelColor(145, 24).alpha(), 0)
                QTest.mouseRelease(button, Qt.LeftButton, pos=pos)
                right = QPoint(174, 11)
                QTest.mousePress(button, Qt.LeftButton, pos=right)
                self.assertIs(wave, button._press_ripple)
                self.assertEqual(wave.origin.toPoint(), right)
                self.assertEqual(wave.fade.currentTime(), 0)
                self.assertTrue(wave.testAttribute(Qt.WA_TransparentForMouseEvents))
                self.assertEqual(wave.focusPolicy(), Qt.NoFocus)
                QTest.mouseRelease(button, Qt.LeftButton, pos=right)
                QTest.qWait(260)
                self.assertTrue(wave.isHidden())
        self.assertEqual(len(clicked), 4)

    def test_custom_surfaces_keyboard_and_reduced_motion(self):
        apply_theme(self.app)
        card = HomeTile("open", "打开", "工程")
        navigation = NavigationButton()
        navigation.setProperty("role", "nav")
        group, _ = detail_group("参数")
        toggle = group.layout().itemAt(0).widget()
        caption = CaptionButton("max", self.host)
        for widget in (card, navigation, group, caption):
            self.layout.addWidget(widget)
        self.host.show()
        for button in (card, navigation, toggle, caption):
            with self.subTest(button=type(button).__name__):
                pos = QPoint(8, 8)
                QTest.mousePress(button, Qt.LeftButton, pos=pos)
                wave = button._press_ripple
                self.assertTrue(wave.isVisible())
                self.assertEqual(wave.mapTo(button, wave.origin.toPoint()), pos)
                QTest.mouseRelease(button, Qt.LeftButton, pos=pos)
        self.app.setProperty("meteorcraftReducedMotion", True)
        navigation.setFocus()
        QTest.keyPress(navigation, Qt.Key_Space)
        wave = navigation._press_ripple
        self.assertEqual(wave.origin.toPoint(), navigation.rect().center())
        self.assertTrue(wave.static)
        self.assertEqual(wave.grow.state(), wave.grow.Stopped)
        QTest.keyRelease(navigation, Qt.Key_Space)
        self.assertTrue(wave.isHidden())
        QTest.mouseClick(navigation, Qt.RightButton)
        self.assertTrue(wave.isHidden())
