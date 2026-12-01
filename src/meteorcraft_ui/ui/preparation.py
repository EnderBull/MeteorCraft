"""Desktop panorama preview and its current action."""
from PyQt5 import QtCore, QtGui, QtWidgets

from ..application.panorama import PROJECTION_LABELS
from .panorama import ImageView
from .theme import TOKENS
from .widgets import WrappedLabel, bind_glyph, frame, label


class _StatusLabel(WrappedLabel):
    def __init__(self, role):
        super().__init__()
        self.setProperty("role", role)
        self.setTextFormat(QtCore.Qt.PlainText)
        self.setWordWrap(True)
        self.hide()

    def setText(self, text):
        super().setText(text)
        self.setVisible(bool(text))


class PanoramaChoice(QtWidgets.QComboBox):
    def __init__(self):
        super().__init__()
        self.setProperty("panoramaChoice", True)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, self.sizePolicy().verticalPolicy())

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtGui.QPen(QtGui.QColor(TOKENS["text_secondary" if self.isEnabled() else "text_tertiary"]), 1.5))
        x, y = self.width() - 14, self.height() // 2
        painter.drawPolyline(QtGui.QPolygon([QtCore.QPoint(x - 4, y - 2), QtCore.QPoint(x, y + 2),
                                              QtCore.QPoint(x + 4, y - 2)]))


class _LocalAngleSlider(QtWidgets.QSlider):
    def mouseDoubleClickEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self.setValue(0)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class PanoramaPreviewView(ImageView):
    """Keep the display raster matched to the viewport's physical pixels."""
    image_replaced = QtCore.pyqtSignal()

    def __init__(self):
        self._source_image = None
        self.frame_angle = 0.
        self.frame_scale = 1.
        super().__init__(viewport_checker=True)
        empty = QtWidgets.QVBoxLayout(self.viewport())
        empty.addStretch()
        self.empty_icon = label()
        bind_glyph(self.empty_icon, "panorama", 40, "canvas_muted")
        empty.addWidget(self.empty_icon, 0, QtCore.Qt.AlignHCenter)
        self.empty_message = label("生成底图预览后在此显示", "muted")
        self.empty_message.setProperty("canvasCaption", True)
        empty.addWidget(self.empty_message, 0, QtCore.Qt.AlignHCenter)
        empty.addStretch()
        for widget in (self.empty_icon, self.empty_message):
            widget.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)

    def set_image(self, image, frame_scale=1.):
        self.image_replaced.emit()
        self._source_image = image
        self.frame_angle = 0.
        self.frame_scale = frame_scale
        self._fit = True
        super().set_image(image)
        self.empty_icon.setVisible(self._pixmap is None)
        self.empty_message.setVisible(self._pixmap is None)

    def replace_framed_image(self, image):
        if self._fit or self._source_image is None:
            self.set_image(image)
            return
        old = self._source_image.size()
        center = self.mapToScene(self.viewport().rect().center())
        scale = self.transform().m11() * old.width() / image.width()
        self.set_image(image)
        self._fit = False
        self._scrollbars(fit=False)
        self.setTransform(QtGui.QTransform.fromScale(scale, scale))
        self.centerOn(center.x()*image.width()/old.width(), center.y()*image.height()/old.height())
        self._show_zoom()

    def frame_rotation(self, angle):
        self.frame_angle = angle
        if self._pixmap is not None:
            bounds = self._pixmap.boundingRect()
            source = self._source_image
            transform = QtGui.QTransform()
            transform.translate(source.width()/2, source.height()/2)
            transform.rotate(angle)
            transform.scale(self.frame_scale*source.width()/bounds.width(),
                            self.frame_scale*source.height()/bounds.height())
            transform.translate(-bounds.width()/2, -bounds.height()/2)
            self._pixmap.setTransform(transform)

    def fit_image(self):
        image = self._source_image
        if image is not None and self._pixmap is not None and not self._changing_view:
            self._scrollbars(fit=True)
            viewport = self.viewport().size() - QtCore.QSize(4, 4)
            size = image.size().scaled(viewport * self.devicePixelRatioF(), QtCore.Qt.KeepAspectRatio)
            if not size.isEmpty() and size != self._pixmap.pixmap().size():
                raster = image.scaled(size, QtCore.Qt.IgnoreAspectRatio, QtCore.Qt.SmoothTransformation)
                pixmap = QtGui.QPixmap.fromImage(raster)
                pixmap.setDevicePixelRatio(1)
                self._pixmap.setPixmap(pixmap)
                self._pixmap.setTransform(QtGui.QTransform.fromScale(
                    image.width() / size.width(), image.height() / size.height()))
        if self._pixmap is not None and not self._changing_view:
            self._changing_view = True
            try:
                self.fitInView(self.sceneRect(), QtCore.Qt.KeepAspectRatio)
                self._show_zoom()
            finally:
                self._changing_view = False
            self.frame_rotation(self.frame_angle)

    def zoom(self, factor):
        if self._fit and self._source_image is not None and self._pixmap is not None:
            self._pixmap.setPixmap(QtGui.QPixmap.fromImage(self._source_image))
            self.frame_rotation(self.frame_angle)
        super().zoom(factor)

    def resizeEvent(self, event):
        self._fit = True
        super().resizeEvent(event)


class PanoramaPreparation:
    def __init__(self, parent):
        self.stage = frame("panoramaStage")
        self.context = QtWidgets.QWidget(parent)
        layout = QtWidgets.QVBoxLayout(self.stage)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.status = label("底图预览", "groupTitle")
        self.status.setFixedHeight(TOKENS["toolbar_height"])
        heading = QtWidgets.QHBoxLayout()
        heading.addWidget(self.status)
        self.detail_notice = label("", "caption", wrap=True)
        heading.addWidget(self.detail_notice, 1)
        self.detail_notice.hide()
        layout.addLayout(heading)
        self.view = PanoramaPreviewView()
        layout.addWidget(self.view, 1)
        self.detail_toggle = QtWidgets.QCheckBox("滚轮放大时显示高清细节")
        self.detail_toggle.setToolTip("使用当前构图已有的接缝，从原片补绘可见区域。")
        self.canvas_tools = tools = QtWidgets.QBoxLayout(QtWidgets.QBoxLayout.LeftToRight)
        layout.addLayout(tools)
        tools.addWidget(self.detail_toggle)
        self.loupe_enabled = QtWidgets.QCheckBox("按住查看 50% 原片细节")
        tools.addWidget(self.loupe_enabled)
        tools.addStretch()
        context_layout = QtWidgets.QVBoxLayout(self.context)
        context_layout.setContentsMargins(0,0,0,0)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        context_layout.addWidget(scroll)
        content = QtWidgets.QWidget()
        scroll.setWidget(content)
        options = QtWidgets.QVBoxLayout(content)
        options.setContentsMargins(0, 0, 8, 0)
        options.setSpacing(8)
        self.step = _StatusLabel("heading")
        options.addWidget(self.step)
        self.hint = _StatusLabel("caption")
        options.addWidget(self.hint)
        self.mode = PanoramaChoice()
        self.mode.addItem("请选择底图类型", "")
        self.mode.model().item(0).setEnabled(False)
        self.mode.addItem("局部接片", "local")
        self.mode.addItem("360° 全景", "surround")
        self.mode.setAccessibleName("底图类型")
        def option_group(title):
            card = frame("group")
            group_layout = QtWidgets.QVBoxLayout(card)
            group_layout.setContentsMargins(10, 8, 10, 8)
            group_layout.setSpacing(4)
            group_layout.addWidget(label(title, "caption"))
            options.addWidget(card)
            return card, group_layout

        _, mode_layout = option_group("底图类型")
        mode_layout.addWidget(self.mode)
        self.projection = PanoramaChoice()
        for key in ("auto", "rectilinear", "cylindrical", "equirectangular", "stereographic", "mercator", "vertical_mercator"):
            self.projection.addItem(PROJECTION_LABELS[key], key)
        self.projection.setAccessibleName("局部接片投影")
        self.projection_card, projection_layout = option_group("自动选择")
        projection_layout.addWidget(self.projection)
        self.local_card, local_layout = option_group("局部构图")
        self.local_card.hide()
        self.wrap_controls = QtWidgets.QWidget()
        wrap_layout = QtWidgets.QVBoxLayout(self.wrap_controls)
        wrap_layout.setContentsMargins(0, 0, 0, 0)
        wrap_row = QtWidgets.QHBoxLayout()
        wrap_row.addWidget(label("水平展开起点", "caption"))
        wrap_row.addStretch()
        wrap_degrees = label("0°", "numeric")
        wrap_row.addWidget(wrap_degrees)
        wrap_layout.addLayout(wrap_row)
        self.wrap_slider = _LocalAngleSlider(QtCore.Qt.Horizontal)
        self.wrap_slider.setProperty("role", "panoramaParameter")
        self.wrap_slider.setAccessibleName("水平展开起点")
        self.wrap_slider.setToolTip("双击滑块将该项归零")
        self.wrap_slider.setRange(-1800, 1800)
        self.wrap_slider.valueChanged.connect(lambda v: wrap_degrees.setText(f"{v/10:g}°"))
        wrap_layout.addWidget(self.wrap_slider)
        local_layout.addWidget(self.wrap_controls)
        self.wrap_controls.hide()
        self.local_sliders = {}
        for name, title, limit in (("pitch", "球面俯仰", 600), ("roll", "球面倾斜", 450),
                                   ("rotation", "画面旋转", 1800)):
            row = QtWidgets.QHBoxLayout()
            row.addWidget(label(title, "caption"))
            value = label("0°", "numeric")
            row.addStretch()
            row.addWidget(value)
            local_layout.addLayout(row)
            slider = _LocalAngleSlider(QtCore.Qt.Horizontal)
            slider.setProperty("role", "panoramaParameter")
            slider.setAccessibleName(title)
            slider.setToolTip("双击滑块将该项归零")
            slider.setRange(-limit, limit)
            slider.valueChanged.connect(lambda angle, caption=value: caption.setText(f"{angle / 10:g}°"))
            local_layout.addWidget(slider)
            self.local_sliders[name] = slider, 10
        self.reset_local = QtWidgets.QPushButton("重置构图")
        local_layout.addWidget(self.reset_local)
        self.rotation = QtWidgets.QDoubleSpinBox()
        self.rotation.setProperty("role", "numeric")
        self.rotation.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
        self.rotation.setRange(-180, 180)
        self.rotation.setDecimals(1)
        self.rotation.setSuffix("°")
        self.rotation.setFixedWidth(72)
        self.rotation.setAccessibleName("360° 构图旋转角度")
        self.rotation.setToolTip("正值顺时针；按回车应用角度")
        self.rotation_card, rotation_layout = option_group("构图旋转")
        self.rotation_card.hide()
        self.rotation_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.rotation_slider.setProperty("role", "panoramaParameter")
        self.rotation_slider.setRange(-1800, 1800)
        self.rotation_slider.setSingleStep(1)
        self.rotation_slider.setPageStep(100)
        self.rotation_slider.setAccessibleName("实时旋转构图")
        rotation_row = QtWidgets.QHBoxLayout()
        rotation_row.addWidget(self.rotation_slider, 1)
        rotation_row.addWidget(self.rotation)
        rotation_layout.addLayout(rotation_row)
        self.adopt_button = QtWidgets.QPushButton("采用底图并前往流星处理")
        self.adopt_button.setProperty("role", "primary")
        self.adopt_button.hide()
        options.addWidget(self.adopt_button)
        self.start = QtWidgets.QPushButton("生成底图预览")
        self.start.setProperty("role", "primary")
        self.start.setObjectName("generatePanorama")
        self.start.setFixedHeight(TOKENS["action_height"])
        options.addWidget(self.start)
        self.export_button = QtWidgets.QPushButton("导出全景图…")
        self.export_button.hide()
        options.addWidget(self.export_button)
        self.materials = QtWidgets.QPushButton("返回素材页")
        self.materials.clicked.connect(lambda: parent._navigate("materials"))
        options.addWidget(self.materials)
        options.addStretch()

    def show_detail_error(self, message=""):
        if message and "接缝" in message:
            message = "普通预览 · 缺少匹配接缝。请点“重新生成预览”恢复高清。"
        elif message:
            message = "普通预览 · " + message
        self.detail_notice.setText(message)
        self.detail_notice.setVisible(bool(message))

    def update(self, mode, projection, count, busy, outcome, can_export=False):
        for widget, value in ((self.mode, mode), (self.projection, projection)):
            with QtCore.QSignalBlocker(widget):
                widget.setCurrentIndex(widget.findData(value))
        needs_type = count >= 2 and not mode
        for control, prop, value in ((self.mode, "currentStep", needs_type),
                                     (self.materials, "role", "subtle"),
                                     (self.start, "role", "primary" if mode and count >= 2 and not can_export else "")):
            if control.property(prop) != value:
                control.setProperty(prop, value)
                control.style().unpolish(control)
                control.style().polish(control)
        self.mode.setEnabled(not busy and count >= 2)
        self.projection_card.setVisible(mode == "local")
        self.local_card.setVisible(mode == "local" and can_export)
        self.rotation_card.setVisible(mode == "surround" and can_export)
        self.projection.setVisible(mode == "local")
        self.rotation.setVisible(mode == "surround")
        self.rotation_slider.setVisible(mode == "surround")
        self.rotation_slider.setEnabled(not busy)
        self.rotation.setEnabled(not busy)
        self.projection.setEnabled(not busy)
        self.start.setEnabled(not busy and bool(mode) and count >= 2)
        self.adopt_button.setVisible(can_export)
        self.adopt_button.setEnabled(can_export and not busy)
        self.export_button.setVisible(can_export)
        self.export_button.setEnabled(can_export and not busy)
        self.materials.setEnabled(not busy)
        self.materials.setVisible(count < 2 or bool(outcome and outcome[0] == "预览未完成"))
        if count < 2:
            title, message = "添加底图照片", "请在素材页选入至少两张相互重叠的照片。"
        elif not mode:
            title, message = "选择底图类型", f"已选入 {count} 张照片。请选择局部接片或 360° 全景。"
        elif outcome:
            title, message = outcome
        else:
            title = "生成底图预览"
            message = f"{count} 张照片 · " + ("天空居中，地景环绕。" if mode == "surround" else "按照片覆盖范围选择投影，也可手动指定。")
        self.step.setText(title)
        self.hint.setText(message)
        self.start.setText("重新生成预览" if can_export else "生成底图预览")
