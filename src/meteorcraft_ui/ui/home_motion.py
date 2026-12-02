"""One opening registration of the two plates in the existing brand artwork."""

from xml.dom import minidom

from PyQt5.QtCore import QByteArray, QRectF, Qt, QVariantAnimation
from PyQt5.QtGui import QIcon, QPainter
from PyQt5.QtSvg import QSvgRenderer
from PyQt5.QtWidgets import QLabel

from . import motion


def _plate_renderers(asset):
    # Keep the original viewBox, transforms and referenced SVG definitions in
    # every layer. Rendering a named QtSvg element alone would fit its own bounds.
    renderers = []
    original = minidom.parse(str(asset))
    for layer in ("tile", "back-print", "sky-print", "meteor", "panorama"):
        document = original.cloneNode(deep=True)
        for group in list(document.getElementsByTagName("g")):
            key = group.getAttribute("id")
            if key in ("tile", "back-print", "sky-print", "meteor", "panorama") and key != layer:
                group.parentNode.removeChild(group)
        renderers.append(QSvgRenderer(QByteArray(document.toxml(encoding="UTF-8"))))
        document.unlink()
    original.unlink()
    return renderers


class HomeBrand(QLabel):
    _seen = False

    def __init__(self, asset):
        super().__init__()
        self.setFixedSize(68, 68)
        self.setPixmap(QIcon(str(asset)).pixmap(68, 68))
        self._asset = asset
        self._layers = ()
        self._phase = 1.0
        self._animation = QVariantAnimation(self)
        self._animation.setDuration(300)
        self._animation.setStartValue(0.0)
        self._animation.setEndValue(1.0)
        self._animation.valueChanged.connect(self._advance)
        self._animation.finished.connect(self._finish)

    def showEvent(self, event):
        super().showEvent(event)
        if HomeBrand._seen:
            return
        HomeBrand._seen = True
        if motion.reduced_motion() or not self._asset.is_file():
            return
        self._layers = _plate_renderers(self._asset)
        self._phase = 0.0
        self._animation.start()

    def _advance(self, value):
        self._phase = value
        self.update()

    def _finish(self):
        self._phase = 1.0
        self._layers = ()
        self.update()

    def hideEvent(self, event):
        self._animation.stop()
        self._finish()
        super().hideEvent(event)

    def paintEvent(self, event):
        if not self._layers:
            return super().paintEvent(event)
        tile, back, sky, meteor, ridge = self._layers
        bounds = QRectF(self.rect())
        painter = QPainter(self)
        tile.render(painter, bounds)
        distance = max(0.0, 1.0 - self._phase / 0.76) ** 3
        back.render(painter, bounds.translated(0, 2.6 * distance))
        upper = bounds.translated(0, -2.2 * distance)
        sky.render(painter, upper)
        trail = min(1.0, max(0.0, (self._phase - 0.48) / 0.52))
        painter.save()
        # The SVG tail begins at x=56 and the glow ends near x=216, before
        # the upper plate transform. Reveal the original trail behind the ridge.
        painter.setClipRect(QRectF(0, 0, self.width() * (0.19 + 0.76 * trail), self.height()))
        meteor.render(painter, upper)
        painter.restore()
        ridge.render(painter, upper)
