"""Keyboard focus visibility shared by every page and dialog."""
import ctypes
import sys

from PyQt5.QtCore import QEvent, QObject, QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QPainter, QPainterPath, QPen

from .theme import TOKENS
from PyQt5.QtWidgets import (
    QAbstractItemView, QApplication, QDialog, QMenu, QProxyStyle, QStyle, QStyleFactory, QWidget,
)


class KeyboardFocusFilter(QObject):
    def eventFilter(self, widget, event):
        if not isinstance(widget, QWidget):
            return False
        kind = event.type()
        if kind in (QEvent.Polish, QEvent.Show):
            combo_popup = widget.metaObject().className() == "QComboBoxPrivateContainer"
            if combo_popup or isinstance(widget, QMenu):
                flags = widget.windowFlags() | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint
                if flags != widget.windowFlags():
                    widget.setWindowFlags(flags)
                widget.setAttribute(Qt.WA_TranslucentBackground)
            if combo_popup:
                widget.layout().setContentsMargins(0, 0, 0, 0)
                view = widget.findChild(QAbstractItemView)
                if view is not None:
                    view.viewport().setAutoFillBackground(False)
        if (sys.platform == "win32" and kind in (QEvent.Polish, QEvent.Show, QEvent.ApplicationPaletteChange)
                and isinstance(widget, QDialog) and widget.isWindow()
                and not widget.windowFlags() & Qt.FramelessWindowHint):
            if kind == QEvent.Polish:
                widget.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
            elif QApplication.platformName() == "windows" and (kind == QEvent.Show or widget.isVisible()):
                try:
                    hwnd = ctypes.c_void_p(int(widget.winId()))
                    theme = QApplication.instance().property("meteorcraftTheme")
                    dark = ctypes.c_int(theme != "light")
                    for attribute in (20, 19):
                        if ctypes.windll.dwmapi.DwmSetWindowAttribute(
                                hwnd, attribute, ctypes.byref(dark), ctypes.sizeof(dark)) == 0:
                            break
                except (OSError, AttributeError):
                    pass  # Older Windows versions can lack dark caption support.
        if kind == QEvent.FocusIn:
            self.mark(widget, event.reason() in (
                Qt.TabFocusReason, Qt.BacktabFocusReason, Qt.ShortcutFocusReason,
            ))
        elif kind == QEvent.FocusOut:
            self.mark(widget, False)
        elif kind == QEvent.MouseButtonPress:
            # A viewport or child editor can receive the click instead of its
            # focused parent; clear the current focus indicator in either case.
            focused = QApplication.focusWidget()
            if focused is not None:
                self.mark(focused, False)
            self.mark(widget, False)
        return False

    @staticmethod
    def mark(widget, value):
        if widget.property("keyboardFocus") == value:
            return
        widget.setProperty("keyboardFocus", value)
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        widget.update()


class KeyboardFocusStyle(QProxyStyle):
    def __init__(self):
        super().__init__(QStyleFactory.create("Fusion"))

    def subElementRect(self, element, option, widget=None):
        rect = super().subElementRect(element, option, widget)
        if (element == QStyle.SE_ItemViewItemCheckIndicator and widget is not None
                and widget.objectName() == "materialsTable"):
            rect.moveCenter(option.rect.center())
        return rect

    def pixelMetric(self, metric, option=None, widget=None):
        if metric in (QStyle.PM_IndicatorWidth, QStyle.PM_IndicatorHeight):
            return TOKENS["check_size"]
        return super().pixelMetric(metric, option, widget)

    def drawPrimitive(self, element, option, painter, widget=None):
        if (element == QStyle.PE_PanelMenu and widget is not None
                and widget.metaObject().className() == "QComboBoxPrivateContainer"):
            return
        if element in (QStyle.PE_IndicatorCheckBox, QStyle.PE_IndicatorItemViewItemCheck):
            size = TOKENS["check_size"]
            box = QRectF(0, 0, size, size)
            box.moveCenter(QRectF(option.rect).center())
            painter.save()
            painter.setRenderHint(QPainter.Antialiasing)
            if not option.state & QStyle.State_Enabled:
                painter.setOpacity(0.5)
            checked = option.state & (QStyle.State_On | QStyle.State_NoChange)
            edge = "check_edge_hover" if option.state & QStyle.State_MouseOver else "check_edge"
            painter.setPen(QPen(QColor(TOKENS["accent_outline" if checked else edge]), 1))
            painter.setBrush(QColor(TOKENS["accent" if checked else "recessed"]))
            painter.drawRoundedRect(box.adjusted(.5, .5, -.5, -.5), 4, 4)
            if checked:
                painter.translate(box.topLeft())
                painter.setPen(QPen(QColor(TOKENS["on_accent"]), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                path = QPainterPath(QPointF(4, 8))
                if option.state & QStyle.State_On:
                    path.lineTo(7, 11)
                    path.lineTo(12, 5)
                else:
                    path.lineTo(12, 8)
                painter.drawPath(path)
            painter.restore()
            return
        # Native Qt item delegates must obey the same modality as the QSS
        # controls; clicking a table row must not add another focus rectangle.
        if element == QStyle.PE_FrameFocusRect:
            if widget is not None and widget.window().metaObject().className() == "QComboBoxPrivateContainer":
                return
            focused = QApplication.focusWidget()
            if focused is None or not focused.property("keyboardFocus"):
                return
        super().drawPrimitive(element, option, painter, widget)
