"""Local press highlights for buttons, including the native Windows caption."""
from math import hypot

from PyQt5.QtCore import QEasingCurve, QEvent, QPointF, QRectF, Qt, QVariantAnimation
from PyQt5.QtGui import QColor, QPainter, QPainterPath, QRadialGradient
from PyQt5.QtWidgets import QApplication, QWidget

from .motion import reduced_motion
from .theme import TOKENS

ACTIVATION_KEYS = (Qt.Key_Space, Qt.Key_Select, Qt.Key_Enter, Qt.Key_Return)


class _PressRipple(QWidget):
    def __init__(self, button):
        card = button.findChild(QWidget, "homeTileSurface", Qt.FindDirectChildrenOnly)
        surface = card if card is not None else button
        super().__init__(surface)
        self.button = button
        self.corner = button.property("rippleRadius")
        if self.corner is None:
            self.corner = TOKENS["radius_panel" if card is not None else "radius_control"]
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.setFocusPolicy(Qt.NoFocus)
        self.keyboard_armed = False
        self.static = False
        self.origin = QPointF()
        self.grow = self._animation(340, QEasingCurve.OutCubic)
        self.fade = self._animation(230, QEasingCurve.InQuad)
        self.grow.finished.connect(self._growth_finished)
        self.fade.finished.connect(self.hide)
        button.pressed.connect(self._key_press)
        button.released.connect(self.release)
        button.installEventFilter(self)
        self.hide()

    def _animation(self, duration, curve):
        animation = QVariantAnimation(self)
        animation.setStartValue(0.)
        animation.setEndValue(1.)
        animation.setDuration(duration)
        animation.setEasingCurve(curve)
        animation.valueChanged.connect(lambda _: self.update())
        return animation

    def _key_press(self):
        if self.keyboard_armed:
            self.start(self.button.rect().center())

    def start(self, point):
        self.keyboard_armed = False
        self.grow.stop()
        self.fade.stop()
        self.fade.setCurrentTime(0)
        self.static = reduced_motion()
        surface = self.parentWidget()
        self.setGeometry(surface.rect())
        self.origin = QPointF(surface.mapFrom(self.button, point) if surface is not self.button else point)
        self.show()
        self.raise_()
        if not self.static:
            self.grow.start()
        self.update()

    def release(self):
        self.keyboard_armed = False
        if self.isHidden():
            return
        if self.static:
            self.hide()
        elif self.fade.state() != self.fade.Running:
            self.fade.start()

    def _growth_finished(self):
        # A popup can take the grab before the initiating button sees a release.
        if not self.button.isDown() or QApplication.activePopupWidget() is not None:
            self.release()

    def eventFilter(self, button, event):
        kind = event.type()
        if kind in (QEvent.Hide, QEvent.WindowDeactivate) or (kind == QEvent.EnabledChange and not button.isEnabled()):
            self.keyboard_armed = False
            self.hide()
        elif kind == QEvent.Resize and not self.isHidden():
            self.setGeometry(self.parentWidget().rect())
        elif ((kind == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton)
              or (kind == QEvent.KeyRelease and not event.isAutoRepeat() and event.key() in ACTIVATION_KEYS)):
            self.release()
        return False

    def hideEvent(self, event):
        self.grow.stop()
        self.fade.stop()
        super().hideEvent(event)

    def paintEvent(self, event):
        light = QApplication.instance().property("meteorcraftTheme") == "light"
        bounds = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        if bounds.isEmpty():
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(bounds, self.corner, self.corner)
        if self.static:
            painter.fillPath(path, QColor(245, 195, 109, 65))
            return
        painter.setClipPath(path)
        painter.setOpacity(1. - self.fade.currentValue())
        dx = max(self.origin.x(), self.width() - self.origin.x())
        dy = max(self.origin.y(), self.height() - self.origin.y())
        radius = 3. + hypot(dx, dy) * self.grow.currentValue()
        glow = QRadialGradient(self.origin, radius)
        glow.setColorAt(0, QColor(255, 248, 225, 105 if light else 58))
        glow.setColorAt(.69, QColor(255, 233, 183, 72 if light else 44))
        glow.setColorAt(.84, QColor(255, 255, 252, 224) if light else QColor(255, 253, 246, 145))
        glow.setColorAt(.93, QColor(215, 157, 58, 95) if light else QColor(255, 233, 181, 72))
        glow.setColorAt(1, QColor(255, 228, 177, 0))
        painter.fillRect(bounds, glow)


def ripple_for(button):
    effect = getattr(button, "_press_ripple", None)
    if effect is None:
        effect = button._press_ripple = _PressRipple(button)
    return effect
