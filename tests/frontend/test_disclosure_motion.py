import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QLineEdit

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.materials import detail_group


class DisclosureMotionTests(unittest.TestCase):
    def test_reverse_in_flight_focus_and_programmatic_restore(self):
        prepare_qt()
        app = QApplication.instance() or QApplication([])
        previous = app.property("meteorcraftReducedMotion")
        self.addCleanup(app.setProperty, "meteorcraftReducedMotion", previous)
        app.setProperty("meteorcraftReducedMotion", False)
        card, fields = detail_group("展开参数")
        self.addCleanup(card.close)
        entry = QLineEdit()
        fields.addWidget(entry)
        card.show()
        card.activateWindow()
        entry.setFocus()
        app.processEvents()
        toggle = card.layout().itemAt(0).widget()
        body = fields.parentWidget()
        expanded_height = body.height()
        toggle.click()
        self.assertTrue(toggle.hasFocus())
        QTest.qWait(50)
        self.assertTrue(body.isVisible())
        self.assertLess(body.height(), expanded_height)
        toggle.click()
        QTest.qWait(340)
        self.assertTrue(body.isVisible())
        self.assertEqual(body.maximumHeight(), 16777215)
        toggle.setChecked(False)
        self.assertTrue(body.isHidden())
        app.setProperty("meteorcraftReducedMotion", True)
        toggle.click()
        self.assertTrue(body.isVisible())
        self.assertEqual(body.maximumHeight(), 16777215)
