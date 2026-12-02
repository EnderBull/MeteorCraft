"""Verify rendered control styling and the Windows launcher version resources."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import QPoint, Qt
from PyQt5.QtGui import QColor, QPalette
from PyQt5.QtWidgets import QApplication, QComboBox, QFrame, QMenu, QPushButton, QStyle, QStyleOptionButton

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.import_dialog import ImportMaterialsDialog
from meteorcraft_ui.ui.meteors import MeteorCanvas
from meteorcraft_ui.ui.theme import TOKENS, apply_theme
from meteorcraft_ui.ui.window import MainWindow


RECIPE = Path(__file__).resolve().parents[2] / "packaging" / "windows"
SPEC = importlib.util.spec_from_file_location("windows_freeze", RECIPE / "freeze.py")
freeze = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(freeze)


class LauncherVersionTests(unittest.TestCase):
    def test_assembly_file_version(self):
        self.assertEqual(freeze.assembly_file_version("1.1"), "1.1.0.0")
        self.assertEqual(freeze.assembly_file_version("1.1.2"), "1.1.2.0")
        self.assertEqual(freeze.assembly_file_version("1.1.2.3"), "1.1.2.3")
        for invalid in ("1", "1.1.2.3.4", "1..2", "1.-2", "1.2rc1", "1.65535"):
            with self.subTest(version=invalid), self.assertRaises(ValueError):
                freeze.assembly_file_version(invalid)

    @unittest.skipUnless(sys.platform == "win32", "requires Windows version resources")
    def test_compiled_launcher_versions(self):
        windows = Path(os.environ["WINDIR"])
        csc = windows / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
        if not csc.is_file():
            self.skipTest("requires the .NET Framework C# compiler")
        powershell = windows / "System32/WindowsPowerShell/v1.0/powershell.exe"
        with TemporaryDirectory() as folder:
            recipe = Path(folder)
            assembly_info = freeze.write_launcher_assembly_info(recipe, freeze.VERSION)
            exe = recipe / "MeteorCraft.exe"
            command = [str(csc), "/nologo", "/target:winexe", "/platform:x64", "/optimize+",
                       "/reference:System.Windows.Forms.dll", f"/out:{exe}",
                       str(RECIPE / "Launcher.cs"), str(assembly_info)]
            compiled = subprocess.run(command, capture_output=True, text=True, errors="replace")
            self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
            versions = subprocess.check_output(
                [str(powershell), "-NoProfile", "-Command",
                 "$version = [Diagnostics.FileVersionInfo]::GetVersionInfo($env:METEOR_LAUNCHER_EXE); "
                 "$version.FileVersion; $version.ProductVersion"],
                env={**os.environ, "METEOR_LAUNCHER_EXE": str(exe)},
                text=True,
            ).splitlines()
            self.assertEqual(versions, [freeze.assembly_file_version(freeze.VERSION), freeze.VERSION])


class ThemeUiTests(unittest.TestCase):
    def setUp(self):
        prepare_qt()
        self.app = QApplication.instance() or QApplication([])
        apply_theme(self.app, "dark")
        self.addCleanup(apply_theme, self.app, "dark")

    def test_material_counter_blends_into_navigation(self):
        window = MainWindow()
        window.allow_close = True
        self.addCleanup(window.close)
        count = window._material_count
        count.setText("8")
        button = count.parentWidget()
        button.resize(160, 40)
        for mode in ("dark", "light"):
            apply_theme(self.app, mode)
            for checked in (True, False):
                with self.subTest(mode=mode, checked=checked):
                    button.setChecked(checked)
                    button.layout().activate()
                    image = button.grab().toImage()
                    x = count.x()
                    y = count.geometry().center().y()
                    self.assertEqual(image.pixelColor(x, y), image.pixelColor(x - 1, y))

    def test_popup_corners_in_both_themes(self):
        combo = QComboBox()
        combo.addItems(["局部接片", "360° 全景"])
        combo.show()
        self.addCleanup(combo.close)
        menu = QMenu()
        menu.addAction("局部接片")
        self.addCleanup(menu.close)
        for mode in ("dark", "light"):
            apply_theme(self.app, mode)
            for control in (combo, menu):
                with self.subTest(mode=mode, control=type(control).__name__):
                    if control is combo:
                        combo.showPopup()
                        popup = combo.view().window()
                    else:
                        menu.popup(QPoint(20, 20))
                        popup = menu
                    self.app.processEvents()
                    self.assertTrue(popup.isVisible())
                    self.assertTrue(popup.testAttribute(Qt.WA_TranslucentBackground))
                    self.assertTrue(popup.windowFlags() & Qt.NoDropShadowWindowHint)
                    image = popup.grab().toImage()
                    self.assertEqual(image.pixelColor(0, 0).alpha(), 0)
                    self.assertEqual(image.pixelColor(image.width() // 2, 2), QColor(TOKENS["surface_1"]))
                    popup.hide()

    def test_switch_themes_and_render_button_border_and_focus(self):
        app = self.app
        button = QPushButton()
        button.resize(96, 32)
        self.addCleanup(button.close)
        button.show()
        button.activateWindow()
        app.processEvents()

        for mode, face in (("dark", "#323232"), ("light", "#ffffff"), ("dark", "#323232")):
            with self.subTest(mode=mode):
                apply_theme(app, mode)
                app.processEvents()
                self.assertEqual(app.property("meteorcraftTheme"), mode)
                self.assertEqual(app.palette().color(QPalette.Button), QColor(face))
                self.assertEqual(app.palette().color(QPalette.Base), QColor(TOKENS["input_bg"]))
                pixels = button.grab().toImage()
                x = pixels.width() // 2
                self.assertEqual(pixels.pixelColor(x, 3), QColor(face))
                if mode == "light":
                    for raised, surrounding in (("button_bg", "recessed"),
                                                 ("segment_active_bg", "recessed"),
                                                 ("nav_active_bg", "bg_nav")):
                        self.assertGreater(QColor(TOKENS[raised]).lightness(),
                                           QColor(TOKENS[surrounding]).lightness())
                    self.assertLess(pixels.pixelColor(x, 0).lightness(), 255)
                    self.assertEqual(pixels.pixelColor(x, 1), QColor(face))
                    button.clearFocus()
                    button.setFocus(Qt.TabFocusReason)
                    app.processEvents()
                    self.assertTrue(button.property("keyboardFocus"))
                    focused = button.grab().toImage()
                    self.assertEqual(focused.pixelColor(x, 1), QColor(TOKENS["accent_outline"]))
                    button.clearFocus()
                else:
                    self.assertGreater(pixels.pixelColor(x, 1).lightness(), QColor(face).lightness())
                    self.assertEqual(pixels.pixelColor(x, 2), QColor(face))

    def test_progress_stop_role_and_floating_shadows_follow_theme(self):
        window = MainWindow()
        window.allow_close = True
        self.addCleanup(window.close)
        dialog = ImportMaterialsDialog("base", window)
        self.addCleanup(dialog.close)
        progress = window.progress_overlay
        self.assertEqual(progress.stop_button.property("role"), "progressStop")
        self.assertEqual(progress.stop_button.styleSheet(), "")
        shadows = (
            progress.progress_card.graphicsEffect(),
            window._banner_shadow,
            window._home_shadow,
            dialog.findChild(QFrame, "importMaterialsPanel").graphicsEffect(),
        )
        dark_color = QColor(TOKENS["float_shadow"])
        for mode in ("dark", "light", "dark"):
            with self.subTest(mode=mode):
                apply_theme(self.app, mode)
                self.app.processEvents()
                expected = QColor(TOKENS["float_shadow"])
                if mode == "light":
                    self.assertNotEqual(expected, dark_color)
                for shadow in shadows:
                    self.assertEqual(shadow.color(), expected)

    def test_meteor_zoom_button_fits_full_text_in_both_themes(self):
        canvas = MeteorCanvas()
        self.addCleanup(canvas.close)
        canvas.resize(480, 320)
        canvas.show()
        button = canvas.pixels
        self.assertEqual(button.parentWidget().objectName(), "meteorZoomBar")
        self.assertEqual(button.text(), "100%")
        for mode in ("dark", "light"):
            with self.subTest(mode=mode):
                apply_theme(self.app, mode)
                self.app.processEvents()
                text_width = button.fontMetrics().horizontalAdvance("100%")
                self.assertGreaterEqual(button.width(), text_width + 10)
                option = QStyleOptionButton()
                button.initStyleOption(option)
                content = button.style().subElementRect(QStyle.SE_PushButtonContents, option, button)
                self.assertGreaterEqual(content.width(), text_width)
