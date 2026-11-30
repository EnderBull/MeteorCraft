"""Select, locate and view an external common TIFF for meteor processing."""

from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets

from .application import calibration_actions as calibration, reference_actions as actions
from .backend.preparation import mapping
from .calibration_actions import CalibrationThread
from .ui.panorama import PanoramaCanvas


def install(controller):
    return ReferenceActions(controller)


class ReferenceActions(QtCore.QObject):
    progress = QtCore.pyqtSignal(str)

    def __init__(self, controller):
        super().__init__(controller)
        self.controller, self.window, self.session = controller, controller.window, controller.session
        self.worker = None
        self.reference_dialog = None
        self.progress.connect(self._show_progress)
        self.button = QtWidgets.QPushButton("选择流星底图")
        self.button.setIconSize(QtCore.QSize(48, 28))
        self._preview_signature = None
        self.menu = QtWidgets.QMenu(self.button)
        self.button.setMenu(self.menu)
        self.generated = self.menu.addAction("使用本工程生成的底图", self.choose_generated)
        self.window._panorama.adopt_button.clicked.connect(lambda: self.choose_generated(open_meteors=True))
        self.choose = self.menu.addAction("选择外部共同底图…", self.choose_reference)
        self.align = self.menu.addAction("重新进行星点对齐", lambda: controller.relative_tools.solve(None))
        self.model = self.menu.addAction("导入共同底图天球模型…", self.choose_model)
        self.view = self.menu.addAction("查看共同底图…", self.view_reference)
        self.menu.aboutToShow.connect(self._update_menu)
        page = self.window._meteors
        self._update_key = None
        self._dismissed_key = None
        self._automatic = False
        from .sky_mask_controller import SkyMasks
        self.sky_masks = SkyMasks(self)
        page.switch_base_button.clicked.connect(self._switch_base)
        page.keep_base_button.clicked.connect(self._keep_base)
        page.sky_mask_button.clicked.connect(self._import_sky_mask)
        page.reference_requested.connect(self.choose_project_panorama)
        page.stitch_review_requested.connect(lambda source_id, candidate_id: self.controller.relative_tools.review_stitch(source_id, candidate_id))
        page.alignment_requested.connect(lambda: self.controller.relative_tools.solve(None))
        self.window.cancel_processing_requested.connect(self.cancel)
        self.window.settings_project_busy_changed.connect(self._set_busy)
        self.refresh()

    def choose_project_panorama(self):
        if self.controller.busy:
            return
        project = self.session.project or {}
        if self.controller.stitching.preview_tiff or project.get(actions.META, {}).get("generated_reference"):
            self.choose_generated()
        else:
            self.window._meteors.navigate("panorama")

    def refresh(self):
        self._set_busy(self.controller.busy)
        self.sky_masks.refresh()
        if self._preview_signature is not None:
            selected = mapping(mapping((self.session.project or {}).get(actions.META)).get(actions.FIELD))
            if selected.get("image_signature") != self._preview_signature:
                self.button.setIcon(QtGui.QIcon())
                self._preview_signature = None

        project = self.session.project or {}
        meta = project.get(actions.META, {})
        old, new = meta.get(actions.FIELD) or {}, meta.get("stitch_preview") or {}
        def sources(record):
            return {tuple(s) for s in mapping(record.get("stitch_geometry")).get("sources", ())
                    if isinstance(s, (list, tuple)) and s}
        related = (old.get("flavor") == new.get("flavor") == "desktop_stitch"
                   and bool(sources(old) & sources(new)))
        def identity(record):
            return (record.get("image_signature"), record.get("stitch_geometry"), record.get("preview_ownership"))
        key = (self.session.path, identity(old), identity(new)) if related and identity(old) != identity(new) else None
        if key != self._update_key:
            self._update_key = key
            self._dismissed_key = None
            self._automatic = False
            if key:
                from meteor_align.geometry_migration import equivalent
                self._automatic = equivalent(old, new)
        self.window._meteors.base_update.setVisible(bool(key and self._dismissed_key != key))
        if key and self._automatic and not self.controller.busy:
            QtCore.QTimer.singleShot(0, self._auto_switch)

    def _auto_switch(self):
        if self._automatic and self._update_key and not self.controller.busy:
            self._switch_base()

    def _import_sky_mask(self):
        captured = self._capture()
        if not captured:
            return
        meta = captured[2][actions.META]
        base = meta[actions.FIELD]
        size = base["size"]
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self.window, f"当前底图天空遮罩 · {size[0]} × {size[1]} · 白色天空，黑色前景",
            str(Path(base["image"]).parent), "灰度遮罩 (*.png)")
        if not path:
            return
        current = self._capture()
        if (current is None or current[0] is not captured[0] or
                current[2].get(actions.META, {}).get(actions.FIELD) != base):
            self.window.show_error("当前底图已变化，请重新选择遮罩。")
            return
        captured = current
        if self.sky_masks.worker:
            self.sky_masks.worker.cancelled.set()
        from meteor_align.target_sky import reviewed_mask
        def complete(mask):
            with self.session._mutex:
                active = calibration._check_current(self.session, captured)
                self.sky_masks.publish(active, mask)
            self.controller._refresh()
            return "已应用当前底图的天空遮罩。"
        self._start(captured, "正在核对天空遮罩…",
                    lambda cancelled: reviewed_mask(base, Path(path).read_bytes()), complete)

    def _keep_base(self):
        self._automatic = False
        self._dismissed_key = self._update_key
        self.window._meteors.base_update.hide()

    def _switch_base(self, checked=False, *, open_meteors=False):
        captured = self._capture()
        if captured is None or not self._update_key:
            return
        self._automatic = False
        project = captured[2]
        new = project[actions.META]["stitch_preview"]
        from meteor_align.geometry_migration import migrate
        verified_inputs = []
        def complete(sources):
            actions.apply_internal_update(self.session, captured, new, sources, verified_inputs=verified_inputs)
            self.controller._refresh()
            if open_meteors:
                self.window._navigate("meteors")
            return "已切换到新版底图。"
        self._start(captured, "正在核对并迁移流星落点…",
                    lambda cancelled: migrate(project, new, cancelled, verified_inputs=verified_inputs), complete)

    def _set_busy(self, busy):
        if not busy and self._automatic:
            QtCore.QTimer.singleShot(0, self._auto_switch)
        self.window._meteors.switch_base_button.setEnabled(not busy)
        self.window._meteors.keep_base_button.setEnabled(not busy)
        self.window._meteors.sky_mask_button.setEnabled(not busy)
        self.window._meteors.sky_retry_button.setEnabled(not busy)
        self.button.setEnabled(not busy and self.session.path is not None)

    @staticmethod
    def _external_reference(project):
        selected = mapping(mapping(project.get(actions.META)).get(actions.FIELD))
        if (selected.get("flavor") == "external" and selected.get("image")
                and selected["image"] == project.get("reference")):
            return selected
        return None

    def _update_menu(self):
        selected = mapping(mapping((self.session.project or {}).get(actions.META)).get(actions.FIELD))
        internal = selected.get("flavor") == "desktop_stitch" and bool(selected.get("stitch_geometry"))
        self.align.setEnabled(internal and bool(self.window._meteors.sources))
        self.generated.setEnabled(bool(self.controller.stitching.preview_tiff or
                                       (self.session.project or {}).get(actions.META, {}).get("generated_reference")))
        available = self._external_reference(self.session.project or {}) is not None
        self.model.setEnabled(available)
        self.view.setEnabled(available)

    def _capture(self):
        if self.controller.busy or self.session.path is None or self.window._meteors.block_manual_draft():
            return None
        try:
            return calibration.capture(self.session)
        except Exception as error:
            self.window.show_error(str(error))
            return None

    def _start(self, captured, message, operation, complete):
        if self.controller.busy or self.session.material_token is not captured[0]:
            return
        self.controller.busy = True
        worker = CalibrationThread(operation, complete, captured, message, self)
        self.worker = worker
        worker.finished.connect(self._finish)
        self.window.show_error("")
        self.window.set_processing_state(True, message=message)
        worker.start()

    def cancel(self):
        if self.worker is not None:
            self.worker.cancelled.set()
            if self.reference_dialog is not None:
                self.reference_dialog.reject()
            self.window.set_processing_state(True, message="正在停止…", stopping=True)

    @QtCore.pyqtSlot()
    def _finish(self):
        worker = self.worker
        if worker is None or self.sender() is not worker:
            return
        worker.wait()
        message, error_text = "", ""
        try:
            calibration.check_current(self.session, worker.captured)
            if worker.cancelled.is_set():
                message = "已停止，工程未改动。"
            elif worker.error:
                raise ValueError(worker.error)
            else:
                message = worker.complete(worker.result) or ""
        except Exception as error:
            error_text = str(error)
        finally:
            self.worker = None
            self.controller.busy = False
            self.window.set_processing_state(False, message=message)
            worker.deleteLater()
        if error_text:
            self.window.show_error(error_text)
        self.controller.processing.flush_pending()

    def _apply(self, captured, record, model=None):
        if self.worker.cancelled.is_set():
            return "已停止，工程未改动。"
        if actions.apply(self.session, captured, record, model):
            if record.get("flavor") == "desktop_stitch":
                self.sky_masks.adopted = (self.session.material_token, record.get("image_signature"),
                                          record.get("stitch_geometry"))
            self.controller._refresh()
            if model and model.get("kind") == "relative_panorama_target_v1":
                return "已采用相对坐标底图。天球流星对齐需要 ICRS 底图，请保存工程。"
            if model:
                return "共同底图和天球坐标已绑定，请保存工程。"
            return "已选择流星底图，请添加流星照片或开始星点对齐。"
        return "共同底图未变化。"

    def view_reference(self):
        captured = self._capture()
        if captured and self._external_reference(captured[2]):
            self._start(captured, "正在读取共同底图预览…",
                        lambda cancelled: self._read_reference(captured, cancelled), self._show_reference)

    def _read_reference(self, captured, cancelled):
        import cv2
        import numpy as np
        from meteor_align.display_color import display_pixels, tiff_is_linear_srgb

        path = captured[2]["reference"]
        record = actions.inspect_image(self.session, path)
        if record["image_signature"] != self._external_reference(captured[2]).get("image_signature"):
            raise ValueError("外部共同底图已变化，请重新选择。")
        if cancelled():
            return
        pixels = self.session._backend.meteors.pixels.read_pixels(path)
        if cancelled():
            return
        width, height = record["size"]
        scale = min(1., 1600 / max(width, height))
        if scale < 1.:
            target = (max(1, round(width * scale)), max(1, round(height * scale)))
            if pixels.shape[2] == 4:
                alpha = pixels[..., 3].astype(np.float32) / 65535
                reduced = cv2.resize(alpha, target, interpolation=cv2.INTER_AREA)
                small = np.empty((target[1], target[0], 4), dtype=np.uint16)
                for channel in range(3):
                    if cancelled():
                        return
                    premultiplied = cv2.resize(pixels[..., channel] * alpha, target, interpolation=cv2.INTER_AREA)
                    small[..., channel] = np.divide(
                        premultiplied, reduced, out=np.zeros_like(reduced), where=reduced > 0,
                    ).round().clip(0, 65535).astype(np.uint16)
                small[..., 3] = (reduced * 65535).round().astype(np.uint16)
                pixels = small
            else:
                pixels = cv2.resize(pixels, target, interpolation=cv2.INTER_AREA)
        pixels = display_pixels(pixels, tiff_is_linear_srgb(path))
        if self.session._backend.signature(path) != record["image_signature"]:
            raise ValueError("读取期间底图已变化，请重新打开。")
        return record, self._qimage(pixels)

    @staticmethod
    def _qimage(pixels):
        height, width, channels = pixels.shape
        image_format = QtGui.QImage.Format_RGBA8888 if channels == 4 else QtGui.QImage.Format_RGB888
        return QtGui.QImage(pixels.data, width, height, pixels.strides[0], image_format).copy()

    def _show_reference(self, data):
        record, image = data
        dialog = QtWidgets.QDialog(self.window)
        dialog.setWindowTitle("共同底图")
        dialog.resize(900, 640)
        layout = QtWidgets.QVBoxLayout(dialog)
        canvas = PanoramaCanvas()
        width, height = record["size"]
        canvas.set_status(Path(record["image"]).name, "共同底图", f"{width}×{height}")
        canvas.image.set_image(image)
        layout.addWidget(canvas, 1)
        close = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        close.rejected.connect(dialog.reject)
        layout.addWidget(close)
        self.reference_dialog = dialog
        try:
            dialog.exec_()
        finally:
            self.reference_dialog = None
            dialog.deleteLater()

    def _show_progress(self, message):
        if self.worker is not None and not self.worker.cancelled.is_set():
            self.window.set_processing_state(True, message=message)

    def choose_generated(self, *, open_meteors=False):
        if open_meteors and self.controller.busy:
            self.window.show_error("工程正在处理，请稍后采用底图。")
            return
        if self._update_key:
            self._switch_base(open_meteors=open_meteors)
            return
        captured = self._capture()
        if captured is None:
            return
        stitch = self.controller.stitching
        stitch.refresh(captured[2])
        pixels = stitch.preview_tiff
        preview_image = stitch.preview_image
        saved = captured[2].get(actions.META, {}).get("generated_reference")
        if pixels:
            composition = stitch.composition
            # Published reference records use the backend's path/size/mtime signature.
            signatures = tuple(row[:3] for row in stitch.geometry_key[1])
            operation = lambda cancelled: actions.generated_image(
                self.session, captured, pixels, composition, signatures)
        elif saved and not open_meteors:
            def operation(cancelled):
                record = actions.inspect_image(self.session, saved["image"])
                if record["image_signature"] != saved["image_signature"]:
                    raise ValueError("工程底图文件已变化，请重新生成。")
                return {**saved, **record, "flavor": "desktop_stitch"}
        else:
            self.window.show_error("请先在全景底图页生成预览。")
            return

        def completed(record):
            message = self._apply(captured, record)
            if open_meteors:
                self._preview_signature = record["image_signature"]
                self.button.setIcon(QtGui.QIcon(QtGui.QPixmap.fromImage(preview_image)))
                self.window._meteors.show_adopted_preview(record["image_signature"], preview_image)
                self.window._navigate("meteors")
            return message

        self._start(captured, "正在采用工程底图…", operation, completed)

    def choose_reference(self):
        captured = self._capture()
        if captured is None:
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self.window, "选择外部共同底图", str(captured[1].parent), "TIFF (*.tif *.tiff)")
        if path:
            self._start(captured, "正在核对外部共同底图…",
                        lambda cancelled: actions.inspect_image(self.session, path),
                        lambda record: self._apply(captured, record))

    def choose_model(self):
        captured = self._capture()
        if captured is None or not self._external_reference(captured[2]):
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self.window, "选择共同底图 Pixel↔ICRS 模型 v3", str(captured[1].parent), "JSON (*.json)")
        if path:
            self._start(captured, "正在核对共同底图天球模型…",
                        lambda cancelled: actions.inspect_model(self.session, captured, path),
                        lambda result: self._confirm(captured, *result))

    def _confirm(self, captured, record, model):
        answer = QtWidgets.QMessageBox.question(
            self.window, "确认共同底图模型归属",
            record["image"] + "\n\n" + calibration.model_report(model)
            + "\n\n请确认模型来自该 TIFF，分辨率、裁剪和朝向一致。数值一致性检查不能验证实际星点位置。",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Cancel,
        )
        return self._apply(captured, record, model) if answer == QtWidgets.QMessageBox.Yes else None
