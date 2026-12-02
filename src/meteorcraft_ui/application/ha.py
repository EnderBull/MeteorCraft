"""File bindings used by the Hα page and by project Save As."""
import hashlib
import json


def project_signature(record):
    if not record:
        return None
    geometry = record.get("stitch_geometry") or {}
    stamps = [record.get("image_signature"), record.get("preview_ownership"),
              geometry.get("pto"), *(geometry.get("sources") or [])]
    if any(isinstance(stamp, list) and stamp[1:] == [-1, -1] for stamp in stamps):
        return None
    fields = ("image_signature", "stitch_geometry", "preview_ownership", "native_size")
    data = {key: record.get(key) for key in fields}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()


def adopted_record(project):
    metadata = project.get("meteorcraft_ui")
    record = metadata.get("selected_reference") if isinstance(metadata, dict) else None
    if (isinstance(record, dict) and record.get("flavor") == "desktop_stitch"
            and record.get("image") == project.get("reference")):
        from meteor_align.stitch_meteor import detail_record

        return detail_record(record, metadata.get("stitch_preview"))
    return None


def _file_rows(state):
    layers = state.get("layers")
    return [row for row in (state.get("base"), *(layers if isinstance(layers, list) else []))
            if isinstance(row, dict) and isinstance(row.get("path"), str) and row["path"]]


def remap_bindings(original, rebound, map_path):
    """Rebind the Hα page's split file stamps and adopted-panorama digest."""
    metadata = original.get("meteorcraft_ui") if isinstance(original, dict) else None
    state = metadata.get("ha") if isinstance(metadata, dict) else None
    if not isinstance(state, dict):
        return
    copied = rebound["meteorcraft_ui"]["ha"]
    for old, new in zip(_file_rows(state), _file_rows(copied)):
        stamp = old.get("signature")
        if isinstance(stamp, list) and len(stamp) == 2 and all(type(n) is int for n in stamp):
            new["signature"] = map_path(old["path"], stamp)[1:]
    base = state.get("base")
    if isinstance(base, dict) and base.get("kind") == "project" and base.get("signature"):
        if base["signature"] == project_signature(adopted_record(original)):
            signature = project_signature(adopted_record(rebound))
            if signature:
                copied["base"]["signature"] = signature


def input_paths(state):
    if not isinstance(state, dict):
        return []
    values = [row["path"] for row in _file_rows(state)]
    settings = state.get("settings")
    if isinstance(settings, dict):
        values.append(settings.get("mask_path"))
    return [path for path in values if isinstance(path, str) and path]
