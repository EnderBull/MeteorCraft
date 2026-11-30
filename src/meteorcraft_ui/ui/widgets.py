"""Shared Qt Widgets and vector artwork for the workspace."""

from pathlib import Path

from PyQt5.QtCore import QByteArray, QEvent, QPointF, QRect, Qt
from PyQt5.QtGui import QColor, QIcon, QPainter, QPixmap, QRadialGradient
from PyQt5.QtSvg import QSvgRenderer
from PyQt5.QtWidgets import (
    QAbstractButton, QApplication, QFrame, QGraphicsDropShadowEffect, QHBoxLayout,
    QLabel, QScrollArea, QSizePolicy, QStyle, QStyleOptionToolButton, QToolButton, QVBoxLayout, QWidget,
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


class HomeBackdrop(QWidget):
    def paintEvent(self, event):
        gradient = QRadialGradient(
            QPointF(self.width() * 0.5, self.height() * 0.44), max(self.width(), self.height()) * 0.58,
        )
        gradient.setColorAt(0, QColor(TOKENS["bg_home_glow"]))
        gradient.setColorAt(1, QColor(TOKENS["bg_base"]))
        painter = QPainter(self)
        painter.fillRect(event.rect(), gradient)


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
        icon.setPixmap(glyph_pixmap(key, self.glyph_size, "on_accent" if primary else "text_primary",
                                    2.2 if primary else 1.8))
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

        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(6)
        shadow.setOffset(0, 2)
        shadow.setColor(QColor(0, 0, 0, 51))
        self.setGraphicsEffect(shadow)
        self._shadow = shadow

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
        self._shadow.setBlurRadius(32 if active else 6)
        self._shadow.setOffset(0, 12 if active else 2)
        self._shadow.setColor(QColor(0, 0, 0, 153 if active else 51))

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
