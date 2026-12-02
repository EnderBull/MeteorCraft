"""Desktop workspace for aligning and combining Hα on a fixed panorama."""

from copy import deepcopy
from math import isfinite
from pathlib import Path

from PyQt5.QtCore import Qt, QItemSelectionModel, QSignalBlocker, QTimer, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices, QPixmap
from PyQt5.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout,
    QListWidgetItem, QPushButton, QSpinBox, QSplitter, QVBoxLayout, QWidget,
)

from . import ha_jobs
from .ha_strip import COVERAGE, SIGNATURE, SOURCE, STATUS, HaStrip
from .ha_view import HaCanvas, ManualPairsDialog, image_point, qimage
from .widgets import frame, label, scroll_area


TIFF_FILTER = "TIFF 图像 (*.tif *.tiff)"
DEFAULT_SETTINGS = {"strength": 100, "protection": 70, "overlap": "max", "region": None, "mask_path": None,
                    "project_mask": False, "suppress_background": True}
PREVIEW_MODES = {"base": "原底图", "emission": "仅看星云", "composite": "合成效果"}


def _state_from(record, *, project_mask_available=False):
    record = deepcopy(record) if isinstance(record, dict) else {}
    settings = {**DEFAULT_SETTINGS, "project_mask": project_mask_available}
    saved = record.get("settings")
    if isinstance(saved, dict):
        for key in ("strength", "protection"):
            if isinstance(saved.get(key), int):
                settings[key] = min(100, max(0, saved[key]))
        if saved.get("overlap") in ("max", "mean"):
            settings["overlap"] = saved["overlap"]
        for key in ("project_mask", "suppress_background"):
            if isinstance(saved.get(key), bool):
                settings[key] = saved[key]
        if isinstance(saved.get("mask_path"), str):
            settings["mask_path"] = saved["mask_path"] or None
        region = saved.get("region")
        if _coordinates(region, 4, integers=True) and 0 <= region[0] < region[2] and 0 <= region[1] < region[3]:
            settings["region"] = list(region)
    base = record.get("base")
    if isinstance(base, dict) and base.get("kind") == "project" and isinstance(base.get("signature"), str):
        base = {"kind": "project", "signature": base["signature"]}
    elif (isinstance(base, dict) and base.get("kind") == "external" and isinstance(base.get("path"), str)
          and _coordinates(base.get("signature"), 2, integers=True)):
        base = {"kind": "external", "path": base["path"], "signature": list(base["signature"])}
    else:
        base = None
    if base is None or base["kind"] != "project" or settings["mask_path"]:
        settings["project_mask"] = False
    seen = set()
    layers = []
    saved_layers = record.get("layers")
    for item in saved_layers if isinstance(saved_layers, list) else ():
        if not isinstance(item, dict) or not isinstance(item.get("path"), str) or not item["path"] or item["path"] in seen:
            continue
        signature = item.get("signature")
        mode = "identity" if item.get("mode") == "identity" else "register"
        layer = _new_layer(item["path"], list(signature) if _coordinates(signature, 2, integers=True) else None,
                           mode=mode, include=item.get("include") is not False)
        coverage = item.get("coverage")
        model = item.get("model")
        if (base and item.get("status") == "ready" and isinstance(model, dict) and
                model.get("kind") in ("identity", "plane", "sphere", "local_warp") and _valid_coverage(coverage)):
            layer.update(status="ready", model=model, coverage=coverage)
        elif item.get("status") == "failed":
            layer["status"] = "failed"
        pairs = item.get("pairs")
        if isinstance(pairs, list) and all(isinstance(pair, dict) and _coordinates(pair.get("source"), 2) and
                                           _coordinates(pair.get("target"), 2) for pair in pairs):
            layer["pairs"] = pairs
        samples = item.get("background_samples")
        if base and isinstance(samples, list):
            layer["background_samples"] = [list(point) for point in samples
                                           if _coordinates(point, 2) and min(point) >= 0]
        if isinstance(item.get("metrics"), dict):
            layer["metrics"] = item["metrics"]
        for key in ("error", "output", "export_error"):
            if isinstance(item.get(key), str):
                layer[key] = item[key]
        seen.add(item["path"])
        layers.append(layer)
    return {"base": base, "layers": layers, "settings": settings,
            **{key: record[key] if isinstance(record.get(key), str) else "" for key in ("directory", "composite")}}


def _coordinates(values, size, *, integers=False):
    expected = int if integers else (int, float)
    return (isinstance(values, (list, tuple)) and len(values) == size and
            all(isinstance(value, expected) and (isinstance(value, int) or isfinite(value)) for value in values))


def _valid_coverage(coverage):
    return (isinstance(coverage, dict) and isinstance(coverage.get("ratio"), (int, float)) and
            0 < coverage["ratio"] <= 1 and _coordinates(coverage.get("bbox"), 4, integers=True) and
            _coordinates(coverage.get("center"), 2))


def _coverage_outlines(coverage):
    outlines = coverage.get("outlines")
    return [path for path in outlines if isinstance(path, list) and len(path) >= 3 and
            all(_coordinates(point, 2) for point in path)] if isinstance(outlines, list) else []


def _new_layer(path, signature, *, mode="register", include=True):
    return {"path": str(path), "signature": signature, "mode": mode, "include": include,
            "status": "pending", "error": "", "model": None, "metrics": None, "coverage": None,
            "pairs": None, "background_samples": [], "output": None, "export_error": ""}


class HaPage(QWidget):
    state_changed = pyqtSignal(dict)
    busy_changed = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._project = None
        self._files_dir = None
        self._stitch_record = None
        self._stitch_signature = None
        self._state = _state_from(None)
        self._job = None
        self._image_size = None
        self._overview = None
        self._preview_cache = {}
        self._preview_mode = "composite"
        self._auto_preview_attempted = False
        self._blink_frames = None
        self._blink_index = 0
        self._blink_bbox = None
        self._point = None
        self._region_start = None
        self._selecting_region = False
        self._sampling_path = None
        self._blink_timer = QTimer(self)
        self._blink_timer.setInterval(600)
        self._blink_timer.timeout.connect(self._tick_blink)
        self._initial_preview_timer = QTimer(self)
        self._initial_preview_timer.setSingleShot(True)
        self._initial_preview_timer.timeout.connect(self._initial_preview)
        self.setAcceptDrops(True)
        self._build()
        self._sync()

    @property
    def busy(self):
        return self._job is not None

    def cancel(self):
        if self._job is not None:
            self._job.cancel.set()
            self._message("正在取消，已完成的单片会保留。")
            self.cancel_button.setEnabled(False)

    def set_context(self, project_path, state, stitch_record, *, files_dir=None):
        project_path = Path(project_path) if project_path is not None else None
        stitch_record = stitch_record if isinstance(stitch_record, dict) else None
        state = _state_from(state, project_mask_available=bool((stitch_record or {}).get("_sky_mask")))
        current = self._stitch_signature
        incoming = ha_jobs.project_signature(stitch_record)
        same_mask = (self._stitch_record or {}).get("_sky_mask") == (stitch_record or {}).get("_sky_mask")
        same_workspace = project_path == self._project and files_dir == self._files_dir
        if same_workspace and state == self._state and current == incoming and same_mask:
            return
        if self.busy:
            return
        same_canvas = (same_workspace and state["base"] == self._state["base"] and
                       (state["base"] is None or state["base"]["kind"] != "project" or current == incoming))
        self._project, self._state, self._stitch_record = project_path, state, deepcopy(stitch_record)
        self._files_dir = files_dir
        self._stitch_signature = incoming
        if not same_canvas:
            self._clear_view()
        else:
            self._invalidate_preview_cache()
        self._sync()
        if not self._project:
            self._message("请先打开或新建项目。")
        elif self._state["base"] and not self._base_current():
            self._message("固定底图已变化或不可用，请重新选择。")
        elif self._state["base"]:
            self._message("在画布顶部切换原底图、星云信号和合成效果。")
            self._queue_initial_preview()
        else:
            self._message("选择固定底图并加入 Hα TIFF。")

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        toolbar = QHBoxLayout()
        self.project_button = self._button("采用工程全景", self._choose_project)
        self.external_button = self._button("选择外部 RGB TIFF", self._choose_external)
        self.base_label = label(role="caption")
        toolbar.addWidget(self.project_button)
        toolbar.addWidget(self.external_button)
        toolbar.addWidget(self.base_label, 1)
        layout.addLayout(toolbar)

        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.addWidget(self._canvas())
        split.addWidget(self._inspector())
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        split.setSizes([710, 330])
        layout.addWidget(split, 1)

        self.status = label("请先打开或新建项目。", "caption", wrap=True)
        bottom = QHBoxLayout()
        bottom.addWidget(self.status, 1)
        self.cancel_button = self._button("取消任务", self.cancel)
        bottom.addWidget(self.cancel_button)
        layout.addLayout(bottom)

    def _canvas(self):
        stage = frame("stage")
        stage_layout = QVBoxLayout(stage)
        stage_layout.setContentsMargins(8, 6, 8, 8)
        stage_layout.setSpacing(6)
        controls = QHBoxLayout()
        self.preview_status = label("固定底图预览", "caption")
        controls.addWidget(self.preview_status, 1)
        self.fit_button = self._button("适应画面", self._fit_view)
        self.blink_button = self._button("原像素闪烁", self._blink)
        controls.addWidget(self.fit_button)
        controls.addWidget(self.blink_button)
        stage_layout.addLayout(controls)
        mode_bar = frame("panoramaMode")
        modes = QHBoxLayout(mode_bar)
        modes.setContentsMargins(3, 2, 3, 2)
        modes.setSpacing(2)
        group = QButtonGroup(mode_bar)
        self.preview_modes = {}
        for key, title in PREVIEW_MODES.items():
            button = self._button(title, lambda checked=False, view=key: self._preview(view))
            button.setCheckable(True)
            button.setProperty("role", "panoramaMode")
            group.addButton(button)
            modes.addWidget(button, 1)
            self.preview_modes[key] = button
        self.preview_modes["emission"].setToolTip("黑底显示实际增加的红色 Hα 信号，拉亮弱信号供观察。")
        stage_layout.addWidget(mode_bar)
        self.image = HaCanvas()
        self.image.setAccessibleName("Hα 固定底图、星云和合成预览画布")
        self.image.setToolTip("选择一张已配准的素材可查看覆盖轮廓，并为该片选择空天样本。")
        self.image.setAcceptDrops(False)
        self.image.viewport().setAcceptDrops(False)
        self.image.point_selected.connect(self._canvas_point)
        stage_layout.addWidget(self.image, 1)

        self.strip = HaStrip()
        self.strip.itemSelectionChanged.connect(self._selection_changed)
        self.strip.itemChanged.connect(self._toggle_include)
        stage_layout.addWidget(self.strip)

        actions = QHBoxLayout()
        self.add_button = self._button("批量加入 TIFF", self._add_layers)
        self.remove_button = self._button("移出列表", self._remove_layers)
        self.identity_button = self._button("标为已配准", self._set_identity)
        for button in (self.add_button, self.remove_button, self.identity_button):
            actions.addWidget(button)
        actions.addStretch()
        stage_layout.addLayout(actions)
        return stage

    def _inspector(self):
        panel = frame("panel")
        box = QVBoxLayout(panel)
        box.setContentsMargins(12, 10, 12, 10)
        box.setSpacing(8)
        box.addWidget(label("配准与核验", "groupTitle"))
        self.register_button = self._button("处理所有待配准素材", self._register_pending, primary=True)
        self.manual_button = self._button("手工对应星点并重试当前片", self._manual)
        box.addWidget(self.register_button)
        box.addWidget(self.manual_button)
        self.detail_label = label("选择一张 Hα 素材查看配准和覆盖。", "caption", wrap=True)
        self.detail_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        box.addWidget(self.detail_label)

        box.addSpacing(6)
        box.addWidget(label("Hα 星云融合", "groupTitle"))
        form = QFormLayout()
        self.strength = self._percent(form, "星云强度", "strength")
        self.protection = self._percent(form, "底图星点保护", "protection")
        self.overlap = QComboBox()
        self.overlap.addItem("取最强信号", "max")
        self.overlap.addItem("取平均信号", "mean")
        self.overlap.currentIndexChanged.connect(lambda: self._set_setting("overlap", self.overlap.currentData()))
        form.addRow("重叠区域", self.overlap)
        box.addLayout(form)
        self.suppress_background = QCheckBox("提取星云信号")
        self.suppress_background.setToolTip("去除各片天空底色并减弱星晕。关闭后直接叠加原始 Hα 强度。")
        self.suppress_background.toggled.connect(lambda checked: self._set_setting("suppress_background", checked))
        box.addWidget(self.suppress_background)
        row = QHBoxLayout()
        self.sample_button = self._button("选择空天样本", self._select_samples)
        self.clear_samples_button = self._button("清除本片样本", self._clear_samples)
        row.addWidget(self.sample_button)
        row.addWidget(self.clear_samples_button)
        box.addLayout(row)
        self.sample_label = label(role="caption", wrap=True)
        box.addWidget(self.sample_label)
        row = QHBoxLayout()
        self.region_button = self._button("框选合成范围", self._select_region)
        self.clear_region_button = self._button("清除范围", self._clear_region)
        row.addWidget(self.region_button)
        row.addWidget(self.clear_region_button)
        box.addLayout(row)
        self.region_label = label(role="caption", wrap=True)
        box.addWidget(self.region_label)
        row = QHBoxLayout()
        self.mask_button = self._button("选取遮罩 TIFF", self._choose_mask)
        self.clear_mask_button = self._button("清除遮罩", lambda: self._set_setting("mask_path", None))
        row.addWidget(self.mask_button)
        row.addWidget(self.clear_mask_button)
        box.addLayout(row)
        self.mask_label = label(role="caption", wrap=True)
        box.addWidget(self.mask_label)
        self.project_mask = QCheckBox("使用工程天空遮罩")
        self.project_mask.toggled.connect(lambda checked: self._set_setting("project_mask", checked))
        box.addWidget(self.project_mask)
        self.preview_button = self._button("更新合成预览", self._refresh_preview)
        box.addWidget(self.preview_button)

        box.addSpacing(6)
        box.addWidget(label("输出", "groupTitle"))
        self.export_layers_button = self._button("导出独立 Hα TIFF", self._export_layers)
        self.export_layers_button.setToolTip("每片输出为 16 位红色 RGB TIFF，附带覆盖透明通道。")
        self.export_composite_button = self._button("导出合成 RGB TIFF", self._export_composite)
        self.open_directory_button = self._button("打开上次输出目录", self._open_output_directory)
        for button in (self.export_layers_button, self.export_composite_button, self.open_directory_button):
            box.addWidget(button)
        box.addStretch()
        scroll = scroll_area(panel)
        scroll.setMinimumWidth(285)
        return scroll

    def _percent(self, form, title, key):
        control = QSpinBox()
        control.setRange(0, 100)
        control.setSuffix(" %")
        control.valueChanged.connect(lambda value: self._set_setting(key, value))
        form.addRow(title, control)
        return control

    @staticmethod
    def _button(title, handler, *, primary=False):
        button = QPushButton(title)
        if primary:
            button.setProperty("role", "primary")
        button.clicked.connect(handler)
        return button

    def _message(self, text):
        self.status.setText(text)
        self.status.setToolTip(text)

    def _sync(self):
        self._fill_strip()
        settings = self._state["settings"]
        with QSignalBlocker(self.strength), QSignalBlocker(self.protection), QSignalBlocker(self.overlap):
            self.strength.setValue(settings["strength"])
            self.protection.setValue(settings["protection"])
            self.overlap.setCurrentIndex(self.overlap.findData(settings["overlap"]))
        with QSignalBlocker(self.suppress_background):
            self.suppress_background.setChecked(settings["suppress_background"])
        self._refresh_controls()

    def _selected_rows(self):
        return sorted(index.row() for index in self.strip.selectedIndexes())

    def _current_layer(self):
        rows = self._selected_rows()
        return self._state["layers"][rows[0]] if len(rows) == 1 else None

    def _base_current(self):
        base = self._state["base"]
        if base is None:
            return False
        signature = (self._stitch_signature if base["kind"] == "project"
                     else ha_jobs.file_signature(base["path"]))
        return signature is not None and signature == base["signature"]

    def _status_of(self, layer, base_current):
        if ha_jobs.file_signature(layer["path"]) != layer["signature"] or not layer["signature"]:
            return "文件已变化"
        if layer["status"] == "ready" and not base_current:
            return "需重新配准"
        if layer["status"] == "failed":
            return "处理失败"
        if layer["mode"] == "identity":
            return "已配准" if layer["status"] == "ready" else "待验证尺寸"
        return "已对齐" if layer["status"] == "ready" else "待配准"

    def _fill_strip(self, selected=None):
        current = self.strip.currentItem()
        current_path = current.data(SOURCE) if current is not None else None
        if selected is None:
            selected = [item.data(SOURCE) for item in self.strip.selectedItems()]
        selected = set(selected)
        base_current = self._base_current()
        scroll = self.strip.horizontalScrollBar().value()
        with QSignalBlocker(self.strip):
            self.strip.clear()
            for layer in self._state["layers"]:
                status = self._status_of(layer, base_current)
                coverage = layer.get("coverage") if status in ("已对齐", "已配准") else None
                ratio = f"{coverage['ratio']:.1%}" if coverage else "—"
                item = QListWidgetItem(Path(layer["path"]).name)
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                item.setData(SOURCE, layer["path"])
                item.setData(SIGNATURE, layer["signature"] if status != "文件已变化" else None)
                item.setData(STATUS, status)
                item.setData(COVERAGE, ratio)
                item.setData(Qt.AccessibleDescriptionRole, f"{status}，覆盖 {ratio}。按空格切换叠加。")
                item.setToolTip("\n".join(filter(None, (layer["path"], layer.get("error"),
                                                      "红色显示 Hα 星云信号，勾选参与叠加。"))))
                item.setCheckState(Qt.Checked if layer["include"] else Qt.Unchecked)
                self.strip.addItem(item)
                item.setSelected(layer["path"] in selected)
                if layer["path"] == current_path:
                    self.strip.setCurrentItem(item, QItemSelectionModel.NoUpdate)
            self.strip.doItemsLayout()
            self.strip.horizontalScrollBar().setValue(scroll)
        self.strip.schedule()

    def _selection_changed(self):
        if self._blink_frames is not None:
            self._show_overview()
        self._refresh_controls()

    def _refresh_controls(self):
        enabled = self._project is not None and not self.busy
        base = self._state["base"]
        base_current = self._base_current()
        fixed = enabled and base_current
        layers = self._state["layers"]
        chosen = [layers[row] for row in self._selected_rows()]
        current = chosen[0] if len(chosen) == 1 else None
        settings = self._state["settings"]

        self.project_button.setEnabled(enabled and bool(self._stitch_record))
        self.project_button.setToolTip("先在全景底图页采用工程全景。" if not self._stitch_record else "使用工程全景的原生尺寸。")
        self.external_button.setEnabled(enabled)
        base_text = "工程全景" if base and base["kind"] == "project" else Path(base["path"]).name if base else "未选底图"
        if self._image_size:
            base_text += f"  ·  {self._image_size[0]} × {self._image_size[1]} px"
        self.base_label.setText(base_text)
        self.base_label.setToolTip(base.get("path", base_text) if base else "")
        self.strip.setEnabled(enabled)
        self.add_button.setEnabled(enabled)
        self.remove_button.setEnabled(enabled and bool(chosen))
        self.identity_button.setEnabled(enabled and bool(chosen))
        self.identity_button.setText("改为重新配准" if chosen and all(row["mode"] == "identity" for row in chosen)
                                     else "标为已配准")
        available = self._ready_layers() if base_current else []
        ready = available if fixed else []
        has_signal = any(layer["include"] for layer in ready)
        self._update_coverage_overlay([layer for layer in chosen if layer in available])
        pending = any(layer["status"] != "ready" for layer in layers)
        self.register_button.setEnabled(fixed and pending)
        self.manual_button.setEnabled(bool(fixed and current and current["mode"] != "identity" and
                                            ha_jobs.file_signature(current["path"]) == current["signature"]))
        self.blink_button.setEnabled(bool(fixed and current in ready))
        self.blink_button.setText("结束闪烁" if self._blink_frames is not None else "原像素闪烁")
        self.fit_button.setEnabled(self._overview is not None or self._blink_frames is not None)
        self.fit_button.setText("恢复 100%" if self._blink_frames is not None else "适应画面")
        self._show_layer_detail(current, current in ready)
        for mode, button in self.preview_modes.items():
            button.setEnabled(fixed and (mode == "base" or has_signal))
        self._update_preview_controls()

        for control in (self.strength, self.protection, self.overlap, self.suppress_background):
            control.setEnabled(enabled)
        self._refresh_sample_controls(current, current in available, fixed)
        self.region_button.setEnabled(fixed and self._overview is not None)
        self.region_button.setText("取消框选" if self._selecting_region else "框选合成范围")
        self.clear_region_button.setEnabled(fixed and settings["region"] is not None)
        region = settings["region"]
        self.region_label.setText(f"合成范围  ({region[0]}, {region[1]}) – ({region[2]}, {region[3]})"
                                  if region else "合成范围为整张底图")
        self._update_region_overlay()
        self.mask_button.setEnabled(fixed)
        mask_path = settings["mask_path"]
        self.clear_mask_button.setEnabled(fixed and mask_path is not None)
        self.mask_label.setText(Path(mask_path).name if mask_path else "自动估计底图天空")
        self.mask_label.setToolTip(mask_path or "")
        project_mask_available = bool((self._stitch_record or {}).get("_sky_mask"))
        self.project_mask.setVisible(bool(base and base["kind"] == "project"))
        self.project_mask.setEnabled(bool(fixed and (project_mask_available or settings["project_mask"])))
        self.project_mask.setToolTip("工程全景还没有匹配的天空遮罩。" if not project_mask_available else "用工程天空遮罩限制叠加。")
        with QSignalBlocker(self.project_mask):
            self.project_mask.setChecked(settings["project_mask"])
        if settings["project_mask"]:
            self.mask_label.setText("工程天空遮罩" if project_mask_available else "工程天空遮罩已不可用")
        self.preview_button.setEnabled(fixed)
        self.export_layers_button.setEnabled(bool(ready))
        self.export_composite_button.setEnabled(has_signal)
        self.open_directory_button.setEnabled(enabled and bool(self._state["directory"]))
        self.cancel_button.setVisible(self.busy)
        self.cancel_button.setEnabled(self.busy and not self._job.cancel.is_set())

    def _update_preview_controls(self):
        if self._blink_frames is None:
            displayed = self._overview[1] if self._overview is not None else "base"
            self.preview_modes[displayed].setChecked(True)
        title = {"composite": "合成", "emission": "星云", "base": "底图"}
        self.preview_button.setText(f"更新{title[self._refresh_view()]}预览")

    def _refresh_view(self):
        return self._preview_mode if self.preview_modes["composite"].isEnabledTo(self) else "base"

    def _refresh_preview(self):
        self._preview(self._refresh_view())

    def _refresh_sample_controls(self, layer, ready, fixed):
        extraction = self._state["settings"]["suppress_background"]
        can_sample = ready and extraction and self._overview is not None and self._blink_frames is None
        if not can_sample or self._sampling_path != layer["path"]:
            self._sampling_path = None
        samples = layer["background_samples"] if ready else []
        self.sample_button.setEnabled(fixed and can_sample)
        self.sample_button.setText("完成选点" if self._sampling_path else "选择空天样本")
        self.clear_samples_button.setEnabled(fixed and bool(samples))
        if not ready:
            note = "在缩略图栏选中一张已配准的素材。"
        elif not extraction:
            note = "开启星云提取后使用空天样本。"
        elif self._sampling_path:
            note = f"已选 {len(samples)} 处。点击轮廓内几处没有星云和亮星的天空。"
        elif samples:
            note = f"本片已选 {len(samples)} 处空天样本。"
        else:
            note = "自动估计本片天空底色，也可手动选样本。"
        self.sample_label.setText(note)
        self.image.set_background_samples(samples if self._blink_frames is None else [], self._image_size)

    def _show_layer_detail(self, layer, ready):
        if not layer:
            self.detail_label.setText("选择一张 Hα 素材查看配准和覆盖。")
            return
        details = [Path(layer["path"]).name]
        if ready:
            coverage = layer["coverage"]
            details.append(f"估算覆盖 {coverage['ratio']:.1%}")
            if bbox := coverage.get("bbox"):
                details.append(f"范围 ({bbox[0]}, {bbox[1]}) – ({bbox[2]}, {bbox[3]}) px")
            metrics = layer.get("metrics") or {}
            if (layer.get("model") or {}).get("kind") == "local_warp":
                method = "局部形变校正" if metrics.get("correction_method") == "local" else "初步投影"
                details.append(f"{method} · {metrics.get('holdout_stars', 0)} 颗独立核对星")
            residual = metrics.get("holdout_p95_px")
            if isinstance(residual, (int, float)):
                details.append(f"独立星点残差 P95 {residual:.2f} px")
            if layer.get("output"):
                details.append(f"已输出 {Path(layer['output']).name}")
        if layer.get("pairs"):
            details.append(f"已录入 {len(layer['pairs'])} 对手工星点")
        details.extend(layer[key] for key in ("error", "export_error") if layer.get(key))
        self.detail_label.setText("\n".join(details))

    def _persist(self):
        self.state_changed.emit(deepcopy(self._state))

    def _invalidate_preview_cache(self):
        self._preview_cache.pop("emission", None)
        self._preview_cache.pop("composite", None)

    def _start_path(self):
        return str(self._project.parent) if self._project else ""

    def _choose_project(self):
        signature = self._stitch_signature
        if signature:
            self._choose_base({"kind": "project", "signature": signature})

    def _choose_external(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择固定 RGB TIFF", self._start_path(), TIFF_FILTER)
        if path:
            path = Path(path).resolve()
            signature = ha_jobs.file_signature(path)
            if signature is None:
                self._message("外部底图无法读取。")
                return
            self._choose_base({"kind": "external", "path": str(path), "signature": signature})

    def _choose_base(self, base):
        def ready(result):
            changed = self._state["base"] != base
            if changed:
                self._clear_view()
                self._state["base"] = base
                self._state["layers"] = [
                    _new_layer(layer["path"], layer["signature"], mode=layer["mode"], include=layer["include"])
                    for layer in self._state["layers"]
                ]
                project_mask = bool(base["kind"] == "project" and (self._stitch_record or {}).get("_sky_mask"))
                self._state["settings"].update(region=None, mask_path=None, project_mask=project_mask)
                self._state["composite"] = ""
                self._fill_strip()
                self._persist()
            self._store_preview(result, "base")
            self._message("固定底图已就绪。")

        if self._state["base"] == base:
            self._preview("base")
            return
        self._base_job("正在读取固定底图…", lambda path, record, cancelled, report:
                       ha_jobs.render_preview(path, [], DEFAULT_SETTINGS, cancelled, record=record), ready, base=base)

    def _add_layers(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "批量加入 Hα TIFF", self._start_path(), TIFF_FILTER)
        self._import_layers(paths)

    def _import_layers(self, paths):
        if not paths:
            return
        layers = self._state["layers"]
        entries = {layer["path"]: index for index, layer in enumerate(layers)}
        selected = []
        updated = 0
        for entry in paths:
            path = str(Path(entry).resolve())
            selected.append(path)
            signature = ha_jobs.file_signature(path)
            if path in entries:
                index = entries[path]
                old = layers[index]
                if old["signature"] == signature:
                    continue
                layers[index] = _new_layer(path, signature, mode=old["mode"], include=old["include"])
            else:
                entries[path] = len(layers)
                layers.append(_new_layer(path, signature))
            updated += 1
        self._fill_strip(selected)
        self._refresh_controls()
        if updated:
            self._invalidate_preview_cache()
            self._persist()
            self._message(f"已加入或更新 {updated} 张 Hα 素材。")

    def _local_tiffs(self, event):
        if self._project is None or self.busy or not self.isEnabled() or not event.mimeData().hasUrls():
            return []
        return [url.toLocalFile() for url in event.mimeData().urls()
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in (".tif", ".tiff") and
                Path(url.toLocalFile()).is_file()]

    def dragEnterEvent(self, event):
        if self._local_tiffs(event):
            event.setDropAction(Qt.CopyAction)
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event):
        paths = self._local_tiffs(event)
        if paths:
            self._import_layers(paths)
            event.setDropAction(Qt.CopyAction)
            event.accept()
        else:
            event.ignore()

    def _remove_layers(self):
        rows = set(self._selected_rows())
        self._state["layers"] = [layer for row, layer in enumerate(self._state["layers"]) if row not in rows]
        self._fill_strip([])
        self._invalidate_preview_cache()
        self._refresh_controls()
        self._persist()
        self._message(f"已从工程列表移出 {len(rows)} 张素材。")

    def _set_identity(self):
        layers = self._state["layers"]
        rows = self._selected_rows()
        mode = "register" if all(layers[row]["mode"] == "identity" for row in rows) else "identity"
        for row in rows:
            layer = layers[row]
            if layer["mode"] != mode:
                layers[row] = _new_layer(layer["path"], layer["signature"], mode=mode, include=layer["include"])
                layers[row]["background_samples"] = layer["background_samples"]
        self._fill_strip()
        self._invalidate_preview_cache()
        self._refresh_controls()
        self._persist()
        if mode == "identity":
            self._message("已标为同画布素材。处理时会核对像素尺寸。")
        else:
            self._message("已改为重新配准。")

    def _toggle_include(self, item):
        self._state["layers"][self.strip.row(item)]["include"] = item.checkState() == Qt.Checked
        self._invalidate_preview_cache()
        self._refresh_controls()
        self._persist()
        self._message("参与合成的素材已更新，请刷新预览。")

    def _set_setting(self, key, value):
        settings = self._state["settings"]
        if settings[key] == value:
            return
        settings[key] = value
        if value and key == "project_mask":
            settings["mask_path"] = None
        elif value and key == "mask_path":
            settings["project_mask"] = False
        self._invalidate_preview_cache()
        self._refresh_controls()
        self._persist()
        self._message("合成设置已更新，请刷新预览。")

    def _choose_mask(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择与固定底图同尺寸的遮罩 TIFF",
                                              self._start_path(), TIFF_FILTER)
        if path:
            self._set_setting("mask_path", str(Path(path).resolve()))

    def _base_job(self, message, operation, callback, *, base=None, partial=False):
        if self.busy:
            return
        base = deepcopy(base if base is not None else self._state["base"])
        if base is None:
            return
        # set_context owns and replaces this record at once. Workers only read it.
        record = self._stitch_record if base["kind"] == "project" else None
        files_dir = self._files_dir

        def perform(cancelled, report):
            path = ha_jobs.resolve_base(base, record, files_dir, cancelled, report)
            if cancelled():
                raise InterruptedError()
            return operation(path, record, cancelled, report)

        worker = ha_jobs.HaJob(self, perform, files_dir)
        worker.progress.connect(self._progress)
        worker.finished.connect(lambda: self._finish_job(worker, callback, partial))
        self._job = worker
        self._message(message)
        self._refresh_controls()
        self.busy_changed.emit(True)
        worker.start()

    def _progress(self, text):
        if self._job is not None and not self._job.cancel.is_set():
            self._message(text)

    def _finish_job(self, worker, callback, partial):
        self._job = None
        worker.deleteLater()
        if worker.result is not None and (partial or not worker.cancel.is_set()):
            callback(worker.result)
        if worker.cancel.is_set():
            self._message("任务已取消。已完成的输出或配准结果已保留。" if partial else "任务已取消。")
        elif worker.error:
            self._message(worker.error)
        self._refresh_controls()
        if not self.busy:
            self.busy_changed.emit(False)

    def _merge_layers(self, updates):
        keyed = {update["path"]: update for update in updates}
        for layer in self._state["layers"]:
            layer.update(keyed.get(layer["path"], {}))
        self._fill_strip()
        if any("model" in update for update in updates):
            self._invalidate_preview_cache()
        self._persist()

    def _register_pending(self):
        pending = [layer for layer in self._state["layers"] if layer["status"] != "ready"]
        if pending:
            self._register(pending)

    def _register(self, layers):
        layers = deepcopy(layers)
        base = self._state["base"]
        expected_base = base["signature"] if base["kind"] == "external" else None

        def settled(result):
            self._image_size, updates = result
            self._merge_layers(updates)
            ready = sum(update["status"] == "ready" for update in updates)
            self._message(f"{ready} 张对齐，{len(updates) - ready} 张处理失败。选择单片查看详情。")

        self._base_job("正在准备固定底图和星场…", lambda path, record, cancelled, report:
                       ha_jobs.register_layers(path, record, layers, cancelled, report, expected_base=expected_base),
                       settled, partial=True)

    def _manual(self):
        layer = self._current_layer()
        if not layer:
            return
        snapshot = deepcopy(layer)

        def pick(result):
            base_path, *images = result
            if not self.isVisible():
                return

            def read_region(kind, point, cancelled):
                return ha_jobs.manual_region(base_path, snapshot, kind, point, cancelled)

            dialog = ManualPairsDialog(self, *images, snapshot["pairs"] or [], read_region, files_dir=self._files_dir)
            if dialog.exec_() == QDialog.Accepted:
                layer["pairs"] = dialog.pairs
                self._persist()
                self._register([layer])
            else:
                self._message("已关闭手工对应点。")
            dialog.deleteLater()

        self._base_job("正在准备手工对应点画面…", lambda path, record, cancelled, report:
                       ha_jobs.manual_images(path, snapshot, cancelled), pick)

    def _ready_layers(self):
        return [layer for layer in self._state["layers"] if self._has_model(layer) and
                ha_jobs.file_signature(layer["path"]) == layer["signature"]]

    @staticmethod
    def _has_model(layer):
        return bool(layer["status"] == "ready" and layer.get("model") and layer["signature"])

    def showEvent(self, event):
        super().showEvent(event)
        self._queue_initial_preview()

    def _queue_initial_preview(self):
        if self.isVisible() and self._overview is None and not self._auto_preview_attempted:
            self._initial_preview_timer.start(0)

    def _initial_preview(self):
        base = self._state["base"]
        if (not self.isVisible() or self.busy or self._overview is not None or self._auto_preview_attempted or
                not base or base["kind"] != "external" or not self._base_current() or base["signature"][0] > 48 * 1024**2):
            return
        self._auto_preview_attempted = True

        def ready(result):
            if result:
                self._store_preview(result, "base")
                if not self._selected_rows():
                    available = self._ready_layers()
                    first = next((i for i, layer in enumerate(self._state["layers"]) if layer in available), None)
                    if first is not None:
                        self.strip.setCurrentRow(first)
                self._message("固定底图预览已载入。")
            else:
                self._message("在画布顶部选择要查看的预览。")

        self._base_job("正在读取固定底图预览…", lambda path, record, cancelled, report:
                       ha_jobs.render_preview(path, [], DEFAULT_SETTINGS, cancelled, small_only=True), ready)

    def _preview(self, view):
        if self.busy:
            return
        cached = self._preview_cache.get(view)
        if cached and ha_jobs.signatures_current(cached[0]):
            self._preview_mode = view
            blinking = self._blink_frames is not None
            self._use_preview(view)
            if blinking:
                self._refresh_controls()
            else:
                self._update_preview_controls()
            self._message(f"正在查看{PREVIEW_MODES[view]}。")
            return
        if cached:
            if view == "base":
                self._preview_cache.clear()
            else:
                self._invalidate_preview_cache()
        if not self._base_current():
            self._refresh_controls()
            self._message("固定底图已变化或不可用，请重新选择。")
            return
        if self._blink_frames is not None:
            self._show_overview()

        # Models are replaced wholesale on re-registration and only read by preview workers.
        layers = []
        if view != "base":
            layers = [{"path": layer["path"], "signature": layer["signature"], "mode": layer["mode"],
                       "model": layer["model"], "background_samples": deepcopy(layer["background_samples"])}
                      for layer in self._state["layers"] if layer["include"] and self._has_model(layer)]
        settings = deepcopy(self._state["settings"]) if layers else DEFAULT_SETTINGS

        def ready(result):
            self._preview_mode = view
            rendered = self._store_preview(result, view)
            self._message(f"{PREVIEW_MODES[rendered]}预览已更新。")

        self._base_job("正在生成预览…", lambda path, record, cancelled, report:
                       ha_jobs.render_preview(path, layers, settings, cancelled, record=record), ready)

    def _store_preview(self, result, view):
        images, size, base_inputs, signal_inputs = result
        for mode, array in images.items():
            self._preview_cache[mode] = (base_inputs if mode == "base" else signal_inputs,
                                         QPixmap.fromImage(qimage(array)))
        self._image_size = size
        rendered = view if view in images else "base"
        self._use_preview(rendered)
        return rendered

    def _use_preview(self, view):
        image = self._preview_cache[view][1]
        if self._overview is None or self._overview[0] is not image or self._blink_frames is not None:
            self._overview = (image, view)
            self._show_overview(keep_position=True)

    def _show_overview(self, *, keep_position=False):
        keep_position = keep_position and self._blink_frames is None
        self._stop_blink()
        if self._overview is not None:
            image, view = self._overview
            self.preview_status.setText(f"{PREVIEW_MODES[view]}预览")
            self.image.set_overview(image, keep_position=keep_position)
        else:
            self.preview_status.setText("固定底图预览")
            self.image.set_image(None)
        self._update_region_overlay()

    def _clear_view(self):
        self._overview = None
        self._preview_cache.clear()
        self._preview_mode = "composite"
        self._image_size = None
        self._auto_preview_attempted = False
        self._selecting_region = False
        self._region_start = None
        self._sampling_path = None
        self._point = None
        self._show_overview()

    def _fit_view(self):
        if self._blink_frames is not None:
            self.image.original_pixels()
        else:
            self.image.fit_image()

    def _blink(self):
        if self._blink_frames is not None:
            self._show_overview()
            self._refresh_controls()
            return
        layer = deepcopy(self._current_layer())
        if layer:
            center = self._point or layer["coverage"].get("center")
            self._base_job("正在读取原像素核验区域…", lambda path, record, cancelled, report:
                           ha_jobs.blink_images(path, layer, center, cancelled), self._start_blink)

    def _start_blink(self, result):
        if not self.isVisible():
            return
        base, warped, self._blink_bbox = result
        self._selecting_region = False
        self._region_start = None
        self._sampling_path = None
        self._blink_frames = (qimage(base), qimage(warped))
        self._blink_index = 1
        self.image.set_crop_overlay(None)
        self.image.set_coverage_outlines([], None)
        self.image.set_background_samples([], None)
        self._tick_blink()
        self.image.original_pixels()
        self._blink_timer.start()
        self._message("正在交替查看固定底图和选中 Hα 的同一片原像素。")

    def _tick_blink(self):
        self._blink_index = 1 - self._blink_index
        self.image.set_image(self._blink_frames[self._blink_index])
        title = "Hα 原像素" if self._blink_index else "固定底图原像素"
        x, y = self._blink_bbox[:2]
        self.preview_status.setText(f"{title}  ·  左上角 ({x}, {y}) px")

    def _stop_blink(self):
        self._blink_timer.stop()
        self._blink_frames = None
        self._blink_bbox = None

    def hideEvent(self, event):
        self._sampling_path = None
        if self._blink_frames is not None:
            self._show_overview()
        self._refresh_controls()
        super().hideEvent(event)

    def _select_region(self):
        if self._blink_frames is not None:
            self._show_overview()
        self._sampling_path = None
        self._selecting_region = not self._selecting_region
        self._region_start = None
        self._refresh_controls()
        self._message("在画面上点击矩形的第一个角。" if self._selecting_region else "已取消框选。")

    def _canvas_point(self, x, y):
        if self._image_size is None or self._blink_frames is not None or self.busy or not self._base_current():
            return
        point = image_point(x, y, self._image_size)
        if self._sampling_path:
            self._add_sample([round(value) for value in point])
        elif not self._selecting_region:
            self._point = point
            self._message(f"原像素核验中心设为 ({round(point[0])}, {round(point[1])})。")
        elif self._region_start is None:
            self._region_start = point
            self._message("点击矩形的对角。")
        else:
            start, self._region_start = self._region_start, None
            self._selecting_region = False
            x0, x1 = sorted((round(start[0]), round(point[0])))
            y0, y1 = sorted((round(start[1]), round(point[1])))
            self._set_setting("region", [x0, y0, x1 + 1, y1 + 1])
            self._refresh_controls()

    def _select_samples(self):
        if self._sampling_path:
            self._sampling_path = None
            self._message("已结束选点。刷新星云或合成预览可查看变化。")
        elif layer := self._current_layer():
            self._sampling_path = layer["path"]
            self._selecting_region = False
            self._region_start = None
            self._message("在所选片的覆盖轮廓内，点击几处没有星云和亮星的天空。")
        self._refresh_controls()

    def _add_sample(self, point):
        layer = self._current_layer()
        if not layer or layer["path"] != self._sampling_path or layer not in self._ready_layers():
            self._sampling_path = None
            self._refresh_controls()
            return
        if not self.image.coverage_contains(point, self._image_size):
            self._message("请选择当前片覆盖范围内的天空。")
            return
        samples = layer["background_samples"]
        if point not in samples:
            samples.append(point)
            self._invalidate_preview_cache()
            self._refresh_controls()
            self._persist()
            self._message(f"已记录本片第 {len(samples)} 处空天样本 ({point[0]}, {point[1]})。")

    def _clear_samples(self):
        layer = self._current_layer()
        if layer and layer["background_samples"]:
            layer["background_samples"].clear()
            self._invalidate_preview_cache()
            self._refresh_controls()
            self._persist()
            self._message("已清除本片空天样本。刷新预览后使用自动估计。")

    def _clear_region(self):
        self._selecting_region = False
        self._region_start = None
        self._set_setting("region", None)

    def _update_region_overlay(self):
        region = self._state["settings"]["region"]
        if (region and self._image_size and self._blink_frames is None and not self._sampling_path and
                (self._selecting_region or self._overview is not None and self._overview[1] != "base")):
            width, height = self._image_size
            self.image.set_crop_overlay([region[0] / width, region[1] / height,
                                         region[2] / width, region[3] / height])
        else:
            self.image.set_crop_overlay(None)

    def _update_coverage_overlay(self, chosen):
        groups = []
        if self._overview is not None and self._blink_frames is None:
            for layer in chosen:
                if coverage := layer.get("coverage"):
                    groups.append((_coverage_outlines(coverage), coverage["bbox"]))
        self.image.set_coverage_outlines(groups, self._image_size)

    def _choose_directory(self):
        previously = self._state["directory"] or self._start_path()
        directory = QFileDialog.getExistingDirectory(self, "选择 Hα TIFF 输出目录", previously)
        if directory:
            directory = Path(directory).resolve()
            self._state["directory"] = str(directory)
            self._persist()
            return directory
        return None

    def _export_layers(self):
        directory = self._choose_directory()
        if directory is None:
            return
        layers = deepcopy(self._ready_layers())

        def settled(updates):
            self._merge_layers(updates)
            count = sum(bool(update.get("output")) for update in updates)
            self._message(f"已导出 {count} 个独立 16 位红色 RGB TIFF（带透明通道），{len(updates) - count} 张输出失败。")

        self._base_job("正在导出各片 16 位红色 RGB TIFF（带透明通道）…", lambda path, record, cancelled, report:
                       ha_jobs.export_layers(path, layers, directory, cancelled, report), settled, partial=True)

    def _export_composite(self):
        directory = self._choose_directory()
        layers = deepcopy([layer for layer in self._ready_layers() if layer["include"]])
        settings = deepcopy(self._state["settings"])
        if directory is None:
            return

        def settled(path):
            self._state["composite"] = str(path)
            self._persist()
            self._message(f"已导出合成 TIFF：{Path(path).name}")

        self._base_job("正在合成 RGB TIFF…", lambda path, record, cancelled, report:
                       ha_jobs.compose(path, layers, settings, cancelled, directory, record=record), settled, partial=True)

    def _open_output_directory(self):
        directory = self._state["directory"]
        if not Path(directory).is_dir() or not QDesktopServices.openUrl(QUrl.fromLocalFile(directory)):
            self._message("上次输出目录无法打开。")
