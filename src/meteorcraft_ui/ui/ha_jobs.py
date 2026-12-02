"""Background work for the fixed-canvas Hα workspace."""

from pathlib import Path
from threading import Event

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from ..application.ha import project_signature


def file_signature(path):
    try:
        stat = Path(path).stat()
        return [stat.st_size, stat.st_mtime_ns]
    except (OSError, ValueError):
        return None


class HaJob(QThread):
    progress = pyqtSignal(str)

    def __init__(self, parent, operation, files_dir=None):
        super().__init__(parent)
        self.operation = operation
        self.scratch_dir = files_dir
        self.cancel = Event()
        self.result = None
        self.error = ""

    def run(self):
        from meteor_align.ha_image import scratch_directory
        token = scratch_directory.set(self.scratch_dir if self.scratch_dir and self.scratch_dir.is_dir() else None)
        try:
            self.result = self.operation(self.cancel.is_set, self.progress.emit)
        except InterruptedError:
            self.cancel.set()
        except Exception as error:
            self.error = str(error) or type(error).__name__
        finally:
            scratch_directory.reset(token)


def resolve_base(base, record, files_dir, cancelled, report):
    if base["kind"] == "project":
        if not record or base["signature"] != project_signature(record):
            raise ValueError("采用的工程全景已经变化，请重新选定。")
        from meteor_align.ha_reference import project_base

        return Path(project_base(record, files_dir, cancelled=cancelled, progress=report))
    path = Path(base["path"])
    if not base["signature"] or file_signature(path) != base["signature"]:
        raise ValueError("外部底图已移动或修改，请重新选择。")
    return path


def check_source(layer):
    if not layer["signature"] or file_signature(layer["path"]) != layer["signature"]:
        raise ValueError("Hα 文件已移动或修改，请重新加入。")


def signatures_current(observed):
    return all(file_signature(path) == signature for path, signature in observed)


def register_layers(base_path, record, layers, cancelled, report, *, expected_base=None):
    from meteor_align import ha_image, ha_registration

    signature = expected_base if expected_base is not None else file_signature(base_path)

    def check_base():
        if signature is None or file_signature(base_path) != signature:
            raise ValueError("配准期间固定底图已变化，请重新选择底图后再处理。")

    check_base()
    size = ha_image.base_size(base_path)
    target = None
    target_error = None
    updates = []
    for layer in layers:
        if cancelled():
            break
        check_base()
        source = layer["path"]
        report(f"正在处理 {Path(source).name}（{len(updates) + 1}/{len(layers)}）")
        update = {"path": source, "model": None, "coverage": None, "metrics": None,
                  "output": None, "export_error": ""}
        try:
            check_source(layer)
            if layer["mode"] == "identity":
                if ha_image.ha_size(source) != size:
                    raise ValueError("已配准素材的像素尺寸必须与固定底图完全一致。")
                model, metrics = {"kind": "identity"}, {}
            else:
                if target is None and target_error is None:
                    try:
                        target = ha_registration.prepare_target(base_path, stitch_record=record, cancelled=cancelled)
                    except InterruptedError:
                        raise
                    except Exception as error:
                        target_error = str(error) or type(error).__name__
                if target_error:
                    raise ValueError(target_error)
                model, metrics = ha_registration.register(source, target, cancelled=cancelled, pairs=layer.get("pairs"))
            coverage = ha_image.coverage_info(base_path, source, None if layer["mode"] == "identity" else model,
                                              inverse_map=ha_registration.inverse_map, cancelled=cancelled)
            if not coverage.get("ratio"):
                raise ValueError("配准结果在底图内没有有效覆盖。")
            coverage.update(center=list(coverage["center"]), bbox=list(coverage["bbox"]))
            check_source(layer)
            update.update(model=model, metrics=metrics, coverage=coverage, status="ready", error="")
        except InterruptedError:
            break
        except Exception as error:
            if cancelled():
                break
            update.update(status="failed", error=str(error) or type(error).__name__)
        check_base()
        updates.append(update)
    check_base()
    return size, updates


def manual_images(base_path, layer, cancelled):
    from meteor_align import ha_image

    check_source(layer)
    source = ha_image.read_ha(layer["path"])
    height, width = source.shape
    scale = min(1, 2000 / max(width, height))
    if scale < 1:
        source = cv2.resize(source, (max(1, round(width * scale)), max(1, round(height * scale))),
                            interpolation=cv2.INTER_AREA)
    source = _display_ha(source)
    target = ha_image.preview_composite(base_path, [], max_size=2000, cancelled=cancelled)
    return base_path, source, (width, height), target, ha_image.base_size(base_path)


def _display_ha(signal):
    low, high = np.percentile(signal, (10, 99.99))
    scaled = np.clip((signal.astype(np.float32) - low) / max(1, high - low), 0, 1)
    return np.rint(scaled * 255).astype(np.uint8)


def manual_region(base_path, layer, kind, center, cancelled):
    from meteor_align import ha_image

    if kind == "ha":
        check_source(layer)
    path = base_path if kind == "base" else layer["path"]
    if cancelled():
        raise InterruptedError()
    with ha_image._open(path, kind) as (pixels, page):
        height, width = pixels.shape[:2]
        crop_w, crop_h = min(192, width), min(192, height)
        x, y = center
        left = min(max(0, round(x - (crop_w - 1) / 2)), width - crop_w)
        top = min(max(0, round(y - (crop_h - 1) / 2)), height - crop_h)
        right, bottom = left + crop_w, top + crop_h
        crop = pixels[top:bottom, left:right]
        if kind == "base":
            image = ha_image._display(crop[..., :3], page)
        else:
            signal = ha_image._channel(crop)
            alpha = ha_image._alpha(crop)
            image = _display_ha(signal if alpha is None else np.where(alpha > 0, signal, 0))
    if cancelled():
        raise InterruptedError()
    return image, (left, top, right, bottom)


def _next_output(directory, stem):
    path = directory / f"{stem}.tif"
    suffix = 2
    while path.exists():
        path = directory / f"{stem}_{suffix}.tif"
        suffix += 1
    return path


def _sampling_model(layer):
    return None if layer["mode"] == "identity" else layer["model"]


def export_layers(base_path, layers, directory, cancelled, report):
    from meteor_align import ha_image, ha_registration

    updates = []
    for index, layer in enumerate(layers, 1):
        if cancelled():
            break
        source = Path(layer["path"])
        report(f"正在输出 {source.name}（{index}/{len(layers)}）")
        try:
            check_source(layer)
            destination = _next_output(directory, source.stem + "_Ha_对齐")
            path = ha_image.export_aligned(base_path, source, _sampling_model(layer), destination,
                                           inverse_map=ha_registration.inverse_map, cancelled=cancelled)
            updates.append({"path": str(source), "output": str(path), "export_error": ""})
        except InterruptedError:
            break
        except Exception as error:
            if cancelled():
                break
            updates.append({"path": str(source), "export_error": str(error) or type(error).__name__})
    return updates


def _composition_options(base_path, layers, settings, record, cancelled):
    from meteor_align import ha_registration

    pairs = [(layer["path"], _sampling_model(layer)) for layer in layers]
    mask = settings.get("mask_path")
    if pairs and settings.get("project_mask"):
        if not record or not record.get("_sky_mask"):
            raise ValueError("工程天空遮罩已变化或不可用，请在工程中更新遮罩或调整叠加设置。")
        from meteor_align.ha_reference import project_mask

        mask = project_mask(record, base_path, cancelled)
    options = {"strength": settings["strength"] / 100, "star_protection": settings["protection"] / 100,
               "region": settings.get("region"), "mask_path": mask,
               "suppress_background": settings["suppress_background"],
               "background_samples": [layer.get("background_samples", []) for layer in layers],
               "overlap": settings["overlap"], "inverse_map": ha_registration.inverse_map,
               "cancelled": cancelled}
    return pairs, options


def compose(base_path, layers, settings, cancelled, directory=None, *, record=None, view="composite"):
    from meteor_align import ha_image

    if directory is None and view == "base":
        image = ha_image.preview_composite(base_path, [], max_size=1600, cancelled=cancelled, view="base")
        return image, ha_image.base_size(base_path)
    for layer in layers:
        check_source(layer)
    pairs, options = _composition_options(base_path, layers, settings, record, cancelled)
    if directory is None:
        image = ha_image.preview_composite(base_path, pairs, max_size=1600, view=view, **options)
        return image, ha_image.base_size(base_path)
    title = Path(record["_project_path"]).stem if record else base_path.stem
    return ha_image.export_composite(base_path, pairs, _next_output(directory, title + "_Ha_合成"), **options)


def render_preview(base_path, layers, settings, cancelled, *, record=None, small_only=False):
    from meteor_align import ha_image

    # The adopted panorama and its native TIFF are separate files.
    base_inputs = {str(base_path): file_signature(base_path)}
    if record:
        geometry = record.get("stitch_geometry") or {}
        for path, bytes_, mtime in (record["image_signature"], geometry["pto"], *geometry["sources"]):
            base_inputs[path] = [bytes_, mtime]
    if not signatures_current(base_inputs.items()):
        raise ValueError("固定底图已变化，请重新选择。")
    size = ha_image.base_size(base_path)
    if small_only and size[0] * size[1] > 8_000_000:
        return ()

    layer_inputs = {layer["path"]: file_signature(layer["path"]) for layer in layers}
    active = [layer for layer in layers if layer_inputs[layer["path"]] == layer["signature"]]
    if active:
        from meteor_align.sky_segment import MODEL
        layer_inputs[str(MODEL)] = file_signature(MODEL)
        pairs, options = _composition_options(base_path, active, settings, record, cancelled)
        mask = options["mask_path"]
        if mask and str(mask) not in layer_inputs:
            layer_inputs[str(mask)] = file_signature(mask)
        images = ha_image.preview_views(base_path, pairs, max_size=1600, **options)
    else:
        images = {"base": ha_image.preview_composite(base_path, [], max_size=1600, cancelled=cancelled, view="base")}
    if not signatures_current(base_inputs.items()) or not signatures_current(layer_inputs.items()):
        raise ValueError("生成预览期间有文件发生变化，请更新预览。")
    return images, size, tuple(base_inputs.items()), tuple({**layer_inputs, **base_inputs}.items())


def blink_images(base_path, layer, center, cancelled):
    from meteor_align import ha_image, ha_registration

    check_source(layer)
    return ha_image.preview_blink(base_path, layer["path"], _sampling_model(layer), center=center,
                                  inverse_map=ha_registration.inverse_map, cancelled=cancelled)
