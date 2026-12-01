"""Session settings and read-only input snapshots for external-reference meteor delivery."""

import copy
import re
from pathlib import Path

from ..backend.preparation import mapping, panorama_mode
from .meteors import base_record, check_saved_meteors, review_for
from .panorama import PROJECTION_LABELS as PROJECTIONS, panorama_parameters
from .preparation import processing_snapshot

EXPORT_KINDS = ("export_inspect", "export_preview", "export_run")
EXPORT_VIEWS = ("base", "meteors", "composite", "range")
DEFAULT_SETTINGS = {"route": "B", "output_directory": "", "background": True, "meteor_layer_only": False,
                    "bits": 16, "percent": 100, "width": None, "include_base": False}
LAYER_OUTPUTS = {"meteors": "天球流星合并透明层", "mask": "流星灰度蒙版"}
OUTPUTS = {"base": "全景底图", "meteors": "流星合并透明层", "composite": "完整合成图"}


def update_settings(settings, patch):
    if not isinstance(patch, dict) or set(patch) - (DEFAULT_SETTINGS.keys() | {"clipped_confirmation"}):
        raise ValueError("无法识别导出设置。")
    values = {**DEFAULT_SETTINGS, **settings, **patch}
    if values["route"] != "B" or any(type(values[key]) is not bool for key in ("background", "meteor_layer_only")):
        raise ValueError("无法识别输出方式或背景设置。")
    from meteor_align.panorama_output import normalize
    normalize({key: values[key] for key in ("bits", "percent", "width")})
    if type(values["include_base"]) is not bool:
        raise ValueError("独立底图设置无效。")
    directory = values["output_directory"]
    if not isinstance(directory, str) or "\x00" in directory:
        raise ValueError("导出目录无效。")
    if directory and not Path(directory).is_absolute():
        raise ValueError("请选择绝对输出路径。")
    confirmation = values.get("clipped_confirmation", "")
    if not isinstance(confirmation, str) or (confirmation and not re.fullmatch(r"[0-9a-f]{64}", confirmation)):
        raise ValueError("裁切确认无效。")
    if any(values[key] != settings.get(key, DEFAULT_SETTINGS[key]) for key in DEFAULT_SETTINGS):
        values.pop("clipped_confirmation", None)
    return values


def output_items(route, size=None, *, meteor_layer_only=False):
    width, height = size or (None, None)
    labels = LAYER_OUTPUTS if meteor_layer_only else OUTPUTS
    return [dict(key=key, label=name, width=width, height=height, bits=16, dpi=300, alpha=key != "mask", state="pending", path=None, message="待导出") for key, name in labels.items()]


def input_snapshot(project, path, backend, route):
    from meteor_align.project import spherical_reference
    mode = panorama_mode(project)
    if route != "B":
        raise ValueError('旧全景合成流程已退役。桌面拼接入口待重建，可选择外部 TIFF 作为共同底图。')
    current = check_saved_meteors(project, path, backend)
    metadata = mapping(current.get("meteorcraft_ui"))
    selected = mapping(metadata.get("selected_reference"))
    if spherical_reference(current):
        snapshot = processing_snapshot(current, backend, "meteor", mode)
        return dict(snapshot={"sources": snapshot["sources"], "reference": snapshot.get("reference"),
                              "meteorcraft_ui": {"selected_reference": selected,
                                                 "target_sky_mask": metadata.get("target_sky_mask")}}, stitch_group=True)
    adoption = {}
    if metadata.get("selected_reference"):
        from .reference_actions import selected_base

        if selected_base(current, backend) is not None:
            adoption = {**mapping(metadata["selected_reference"]), "selected": True}
    snapshot = processing_snapshot(current, backend, "meteor", mode)
    return dict(snapshot={"schema_version": 1, "sources": snapshot["sources"],
                          "reference": snapshot.get("reference", ""),
                          "reference_astrometry": snapshot.get("reference_astrometry")},
                adoption=copy.deepcopy(adoption), review=copy.deepcopy(review_for(current)),
                valid_base=base_record(current, backend) is not None,
                parameters=panorama_parameters(project))
