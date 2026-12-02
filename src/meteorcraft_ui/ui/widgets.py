"""Shared Qt Widgets and vector artwork for the workspace."""

from math import ceil
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QByteArray, QEvent, QRect, Qt
from PyQt5.QtGui import QColor, QIcon, QImage, QPainter, QPixmap
from PyQt5.QtSvg import QSvgRenderer
from PyQt5.QtWidgets import (
    QAbstractButton, QApplication, QFrame, QGraphicsDropShadowEffect, QHBoxLayout,
    QLabel, QPushButton, QScrollArea, QSizePolicy, QStyle, QStyleOptionToolButton, QToolButton, QVBoxLayout, QWidget,
)

from .theme import TOKENS


BRAND_ASSET = Path(__file__).resolve().parents[1] / "assets" / "meteorcraft-icon.svg"

GLYPHS = {
    "home": '<path d="m3 10 9-7 9 7M5 9v11h5v-6h4v6h5V9" stroke-linecap="round" stroke-linejoin="round"/>',
    "new": '<path d="M12 5v14M5 12h14" stroke-linecap="round"/>',
    "open": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "materials": '<rect x="3" y="7" width="15" height="13" rx="2.5"/><path d="M7 4h12a2 2 0 0 1 2 2v10M5.5 17l3.5-4 3 3 2-2 2 2"/>',
    "panorama": '<path d="M2.5 6.5c5 3 14 3 19 0v11c-5-3-14-3-19 0z" stroke-linejoin="round"/>',
    "meteors": '<path d="M3 20 15 8M9 19l6-6" stroke-linecap="round"/><circle cx="18" cy="6" r="2.5"/>',
    "ha": '<path d="M2 17h5l3-4 3 2 3-11 2 13h4" stroke-linecap="round" stroke-linejoin="round"/>',
    "export": '<path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4" stroke-linecap="round" stroke-linejoin="round"/>',
    "appearance": '<circle cx="12" cy="12" r="8"/><path d="M12 4a8 8 0 0 0 0 16z" fill="currentColor"/>',
    "performance": ('<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="10" y="10" width="4" height="4" rx=".5"/>'
                    '<path d="M9 3v3m6-3v3m-6 12v3m6-3v3M3 9h3m-3 6h3m12-6h3m-3 6h3"/>'),
    "storage": '<rect x="4" y="7" width="16" height="10" rx="2"/><path d="M4 13h16m-5 2h2"/>',
    "info": '<circle cx="12" cy="12" r="8"/><path d="M12 11v5M12 8v1" stroke-linecap="round"/>',
    "settings": ('<path stroke-linejoin="round" d="M10 2h4l.6 2.7 1.6.9 2.6-.9 2 3.5-2 1.8v2l2 1.8-2 3.5-2.6-.8-1.6.9L14 21h-4l-.6-2.6-1.6-.9-2.6.8-2-3.5 2-1.8v-2l-2-1.8 2-3.5 2.6.9 1.6-.9z"/>'
                 '<circle cx="12" cy="11.6" r="3.1"/>'),
}


class WrappedLabel(QLabel):
    """Use the actual text width to reserve every wrapped line."""
    def _update_height(self):
        margins = self.contentsMargins()
        width = max(1, self.width() - margins.left() - margins.right())
        bounds = self.fontMetrics().boundingRect(
            QRect(0, 0, width, 100000), Qt.TextWordWrap, self.text(),
        )
        self.setFixedHeight(bounds.height() + margins.top() + margins.bottom() + 2)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_height()

    def setText(self, text):
        super().setText(text)
        self._update_height()


def label(text="", role=None, wrap=False):
    widget = WrappedLabel(text) if wrap else QLabel(text)
    widget.setTextFormat(Qt.PlainText)
    widget.setWordWrap(wrap)
    if role:
        widget.setProperty("role", role)
    return widget


def frame(name):
    widget = QFrame()
    widget.setObjectName(name)
    return widget


def set_action_height(button):
    # Qt's application stylesheet reapplies its minimum height when the theme changes.
    button.setProperty("workspaceAction", True)
    button.setFixedHeight(TOKENS["action_height"])


class CanvasStage(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("stage")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(8, 6, 8, 8)
        self.body.setSpacing(0)


class PhotoStepper(QWidget):
    def __init__(self, step):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 4)
        row.setSpacing(6)
        self.previous = QPushButton("上一张")
        self.previous.clicked.connect(lambda: step(-1))
        self.position = label(role="caption")
        self.next = QPushButton("下一张")
        self.next.clicked.connect(lambda: step(1))
        self.filename = label(role="caption")
        self.filename.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.status = label(role="caption")
        for control in (self.previous, self.position, self.next):
            row.addWidget(control)
        row.addSpacing(6)
        row.addWidget(self.filename, 1)
        row.addWidget(self.status)

    def set_photo(self, index, total, name, enabled, status=""):
        self.position.setText(f"{index + 1} / {total}")
        self.previous.setEnabled(enabled and index > 0)
        self.next.setEnabled(enabled and index + 1 < total)
        self.filename.setToolTip(name)
        self._fit_filename()
        self.status.setText(status)
        self.status.setVisible(bool(status))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_filename()

    def _fit_filename(self):
        self.filename.setText(self.filename.fontMetrics().elidedText(
            self.filename.toolTip(), Qt.ElideMiddle, self.filename.width()))


class CanvasEmptyState(QFrame):
    def __init__(self, glyph, message=""):
        super().__init__()
        self.setObjectName("emptyCanvas")
        box = QVBoxLayout(self)
        box.setContentsMargins(14, 12, 14, 12)
        box.setSpacing(8)
        box.addStretch(1)
        self.icon = label()
        bind_glyph(self.icon, glyph, 40, "text_tertiary")
        box.addWidget(self.icon, 0, Qt.AlignHCenter)
        self.hint = label(message, "muted", wrap=True)
        self.hint.setAlignment(Qt.AlignCenter)
        box.addWidget(self.hint)
        box.addStretch(1)

    def add_action(self, button):
        button.setProperty("role", "subtle")
        box = self.layout()
        box.insertWidget(box.count() - 1, button, 0, Qt.AlignHCenter)


def scroll_area(widget):
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    scroll.setWidget(widget)
    widget.setAutoFillBackground(False)
    scroll.viewport().setAutoFillBackground(False)
    return scroll


def brand_pixmap(size):
    return QIcon(str(BRAND_ASSET)).pixmap(size, size)


def glyph_pixmap(key, size, token="text_secondary", stroke_width=1.5):
    color = TOKENS[token]
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
        f'fill="none" color="{color}" stroke="{color}" stroke-width="{stroke_width}">{GLYPHS[key]}</svg>'
    )
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    ratio = QApplication.instance().devicePixelRatio()
    pixels = round(size * ratio)
    pixmap = QPixmap(pixels, pixels)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(ratio)
    return pixmap


def bind_glyph(widget, key, size, token="text_secondary", stroke_width=1.5):
    widget._meteorcraft_glyph = (key, size, token, stroke_width)
    _refresh_glyph(widget)


def _refresh_glyph(widget):
    glyph = getattr(widget, "_meteorcraft_glyph", None)
    if glyph is None:
        return
    pixmap = glyph_pixmap(*glyph)
    if isinstance(widget, QLabel):
        widget.setPixmap(pixmap)
    else:
        widget.setIcon(QIcon(pixmap))


def refresh_glyphs(root):
    for widget in (root, *root.findChildren(QWidget)):
        _refresh_glyph(widget)


_DITHER_SIZE = 64
# A fixed, balanced threshold tile breaks up 8-bit bands without visible grain
# or changes between repaints. Its thresholds stay strictly between 0 and 1.
_HOME_DITHER = (
    np.random.default_rng(0).permutation(_DITHER_SIZE ** 2)
    .reshape(_DITHER_SIZE, _DITHER_SIZE).astype(np.float32) + 0.5
) / (_DITHER_SIZE ** 2)


class HomeBackdrop(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._backdrop_key = None
        self._backdrop = QPixmap()
        self.setAttribute(Qt.WA_OpaquePaintEvent)

    @staticmethod
    def _render_backdrop(width, height, ratio, glow, base):
        pixel_width, pixel_height = ceil(width * ratio), ceil(height * ratio)
        radius = max(width, height) * ratio * 0.58
        x2 = ((np.arange(pixel_width, dtype=np.float32) + 0.5 - width * ratio * 0.5) / radius) ** 2
        y2 = ((np.arange(pixel_height, dtype=np.float32) + 0.5 - height * ratio * 0.44) / radius) ** 2
        noise = np.tile(_HOME_DITHER, (1, ceil(pixel_width / _DITHER_SIZE)))[:, :pixel_width]
        # Combine channels with equal endpoints so neutral themes are rounded once.
        channels = {}
        for shift, start, end in zip((16, 8, 0), QColor(glow).getRgb(), QColor(base).getRgb()):
            channels[start, end] = channels.get((start, end), 0) | (1 << shift)
        image = QImage(pixel_width, pixel_height, QImage.Format_RGB32)
        buffer = image.bits()
        buffer.setsize(image.sizeInBytes())
        pixels = np.frombuffer(buffer, dtype=np.uint32).reshape(pixel_height, pixel_width)

        for y in range(0, pixel_height, _DITHER_SIZE):
            rows = slice(y, y + _DITHER_SIZE)
            distance = y2[rows, None] + x2
            np.sqrt(distance, out=distance)
            np.minimum(distance, 1, out=distance)
            # Smoothstep joins the flat outer background with a zero slope.
            blend = distance * distance * (3 - 2 * distance)
            block = pixels[rows]
            block.fill(0xff000000)
            for (start, end), mask in channels.items():
                shade = (start + (end - start) * blend + noise[:len(blend)]).astype(np.uint32)
                block |= shade * mask

        image.setDevicePixelRatio(ratio)
        return QPixmap.fromImage(image)

    def paintEvent(self, event):
        key = self.width(), self.height(), self.devicePixelRatioF(), TOKENS["bg_home_glow"], TOKENS["bg_base"]
        if key != self._backdrop_key:
            self._backdrop = self._render_backdrop(*key)
            self._backdrop_key = key
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._backdrop)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.PaletteChange, QEvent.StyleChange):
            self.update()


class HomeTile(QAbstractButton):
    glyph_size = 18

    def __init__(self, key, title, description, *, width=312, height=139, lift_on_focus=True):
        super().__init__()
        self._lift_on_focus = lift_on_focus
        self.setFixedSize(width, height)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.setAccessibleName(title)
        self.setAccessibleDescription(description)
        self.setText(title)
        primary = key == "new"

        self._card = frame("homeTileSurface")
        self._card.setProperty("primary", primary)
        self._card.setParent(self)
        self._card.setAttribute(Qt.WA_TransparentForMouseEvents)
        self._card.setGeometry(0, 3, width, height - 3)
        card_layout = QVBoxLayout(self._card)
        side = 22 if width >= 312 else 20
        card_layout.setContentsMargins(side, 20, side, 20)
        card_layout.setSpacing(3)
        icon_row = QHBoxLayout()
        icon = label()
        icon.setProperty("role", "homeGlyph")
        icon.setProperty("primary", primary)
        icon.setFixedSize(36, 36)
        icon.setAlignment(Qt.AlignCenter)
        bind_glyph(icon, key, self.glyph_size, "on_accent" if primary else "text_primary", 2.2 if primary else 1.8)
        icon_row.addWidget(icon)
        icon_row.addStretch()
        self._arrow = label("→", "homeArrow")
        self._arrow.setProperty("primary", primary)
        self._arrow.setFixedWidth(20)
        self._arrow.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self._arrow.setContentsMargins(0, 0, 3, 0)
        icon_row.addWidget(self._arrow)
        card_layout.addLayout(icon_row)
        card_layout.addStretch()
        card_layout.addWidget(label(title, "tileTitle"))
        card_layout.addWidget(label(description, "caption"))

        self._shadow = QGraphicsDropShadowEffect(self)
        self._update_shadow()
        self.setGraphicsEffect(self._shadow)

    def paintEvent(self, event):
        # The child frame renders the card. QAbstractButton handles interaction.
        pass

    def enterEvent(self, event):
        super().enterEvent(event)
        self._refresh()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self._refresh()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.click()
            return
        super().keyPressEvent(event)

    def _refresh(self):
        focused = self.hasFocus() and bool(self.property("keyboardFocus"))
        active = self.underMouse() or (focused and self._lift_on_focus)
        self._card.move(0, 0 if active else 3)
        self._card.setProperty("active", active)
        self._card.setProperty("focused", focused)
        self._arrow.setProperty("active", active)
        self._arrow.setContentsMargins(0, 0, 0 if active else 3, 0)
        for widget in (self._card, self._arrow):
            widget.style().unpolish(widget)
            widget.style().polish(widget)
            widget.update()
        self._update_shadow()

    def _update_shadow(self):
        active = self._card.property("active")
        self._shadow.setBlurRadius(32 if active else 6)
        self._shadow.setOffset(0, 12 if active else 2)
        self._shadow.setColor(QColor(TOKENS["tile_shadow_active" if active else "tile_shadow"]))

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.PaletteChange, QEvent.StyleChange) and hasattr(self, "_shadow"):
            self._update_shadow()

    def event(self, event):
        if event.type() == QEvent.DynamicPropertyChange and event.propertyName() == b"keyboardFocus":
            if hasattr(self, "_card"):
                self._refresh()
        return super().event(event)


class ProjectTitle(QLabel):
    """Use the space left by the caption controls, keeping the full project name accessible."""

    def __init__(self):
        super().__init__()
        self.setProperty("role", "tileTitle")
        self.setTextFormat(Qt.PlainText)
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
        self.setMinimumWidth(0)

    def minimumSizeHint(self):
        size = super().minimumSizeHint()
        size.setWidth(0)
        return size

    def paintEvent(self, event):
        rect = self.contentsRect()
        painter = QPainter(self)
        painter.setPen(QColor(TOKENS["text_primary"]))
        painter.drawText(rect, Qt.AlignLeft | Qt.AlignVCenter | Qt.TextSingleLine,
                         self.fontMetrics().elidedText(self.text(), Qt.ElideRight, rect.width()))


class NavigationButton(QToolButton):
    """Selection uses the short side marker; an outline denotes keyboard focus only."""

    def _keyboard_focus(self, value):
        self.setProperty("keyboardFocus", value)
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self._keyboard_focus(event.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason, Qt.ShortcutFocusReason))

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self._keyboard_focus(False)

    def mousePressEvent(self, event):
        self._keyboard_focus(False)
        super().mousePressEvent(event)

    def paintEvent(self, event):
        if self.property("role") == "nav":
            option = QStyleOptionToolButton()
            self.initStyleOption(option)
            option.icon = QIcon()
            option.text = ""
            painter = QPainter(self)
            self.style().drawComplexControl(QStyle.CC_ToolButton, option, painter, self)
            size = self.iconSize().width()
            icon_only = self.toolButtonStyle() == Qt.ToolButtonIconOnly
            x = (self.width() - size) // 2 if icon_only else 12
            self.icon().paint(painter, QRect(x, (self.height() - size) // 2, size, size))
            if not icon_only:
                painter.setPen(QColor(TOKENS["text_primary" if self.isChecked() or self.underMouse() else "text_secondary"]))
                painter.drawText(self.rect().adjusted(12 + size + 10, 0, -12, 0),
                                 Qt.AlignVCenter | Qt.AlignLeft, self.text())
            painter.end()
        else:
            super().paintEvent(event)
        if self.isChecked():
            painter = QPainter(self)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(TOKENS["accent"]))
            painter.drawRoundedRect(3, (self.height() - 18) // 2, 3, 18, 1.5, 1.5)


class InspectorGroup(QFrame):
    def __init__(self, title, description):
        super().__init__()
        self.setObjectName("group")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 10)
        layout.setSpacing(3)

        heading = QToolButton()
        heading.setProperty("role", "group")
        heading.setToolButtonStyle(Qt.ToolButtonTextOnly)
        heading.setCheckable(True)
        heading.setChecked(True)
        heading.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        heading.setAccessibleName(title)
        heading.setMinimumHeight(32)
        heading_row = QHBoxLayout(heading)
        heading_row.setContentsMargins(6, 0, 6, 0)
        title_label = label(title)
        arrow = label("⌄")
        for child in (title_label, arrow):
            child.setAttribute(Qt.WA_TransparentForMouseEvents)
        heading_row.addWidget(title_label)
        heading_row.addStretch()
        heading_row.addWidget(arrow)
        layout.addWidget(heading)

        body = label(description, "muted", wrap=True)
        body.setContentsMargins(6, 0, 6, 0)
        layout.addWidget(body)

        def toggle(expanded):
            arrow.setText("⌄" if expanded else "›")
            body.setVisible(expanded)

        heading.toggled.connect(toggle)
        toggle(True)
