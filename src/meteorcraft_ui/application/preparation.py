"""Build preparation snapshots and merge only validated processing fields."""

import copy
import hashlib
import json
from pathlib import Path

from ..backend.preparation import mapping, material_role, panorama_mode
from .manual import FIELDS as MANUAL_FIELDS, SIGNATURE_FIELD as MANUAL_SIGNATURE


PURPOSES = ("base", "meteor")
KINDS = ("classify", "solve", "settings")
_ROLE_INPUTS = ("content_role", "sky_edge_exclusion_required", "calibration_sky_region")
_RESULT_FIELDS = {
    "classify": ("classification_suggestion", "content_role", "role_confirmed_by",
                 "sky_edge_exclusion_required", "astrometry", "last_catalog_solve"),
    "solve": ("astrometry", "last_catalog_solve"),
}


def processing_snapshot(project, backend, purpose, mode):
    snapshot = copy.deepcopy(project)
    snapshot["sources"] = [
        source for source in snapshot["sources"] if backend.enabled(source, purpose)
    ]
    for source in snapshot["sources"]:
        source["enabled"] = True
        source["content_role"] = material_role(source)
        if purpose == "base":
            for key in (*MANUAL_FIELDS, MANUAL_SIGNATURE, "canvas_status"):
                source.pop(key, None)
        if source["content_role"] in ("ground", "unclassified"):
            source.pop("sky_edge_exclusion_required", None)
    by_id = {source["id"]: source.get("group_id") for source in snapshot["sources"]}
    for group in snapshot.get("groups", []):
        if by_id.get(group.get("anchor_id")) != group["id"]:
            group["anchor_id"] = None
    snapshot["panorama"] = {**mapping(snapshot.get("panorama")), "mode": mode}
    return snapshot


def geometry_preferences(project):
    panorama = mapping(project.get("panorama"))
    return {key: panorama[key] for key in ("geometry", "use_optical_prior") if key in panorama}


def processing_inputs(project, backend, purpose, *, include_manual=False):
    fields = (
        "id", "path", "original_path", "usage", "enabled", "base_enabled", "meteor_enabled", "content_role",
        "role_confirmed_by", "sky_edge_exclusion_required", "calibration_sky_region", "astrometry", "group_id",
    )
    if include_manual:
        fields += (*MANUAL_FIELDS, MANUAL_SIGNATURE)
    return {
        "sources": [{key: source[key] for key in fields if key in source}
                    for source in project["sources"] if backend.enabled(source, purpose)],
        "mode": panorama_mode(project),
        "geometry_preferences": geometry_preferences(project),
        "mode_confirmed": project.get("panorama_mode_confirmed"),
        "settings": project.get("catalog_solver_settings"),
    }


def role_changes(source, role, signature):
    changes = {"content_role": role, "role_confirmed_by": "user"}
    if role in ("sky", "mixed"):
        # Keep a previously excluded sky edge even when the user chooses the sky group.
        suggestion = mapping(source.get("classification_suggestion"))
        region = mapping(source.get("astrometry")).get("sky_region")
        suggested = False
        if role == "sky" and suggestion.get("sky_edge_exclusion_suggested"):
            try:
                suggested = signature(source["path"]) == suggestion.get("image_signature")
            except OSError:
                pass
        if (
            role == "mixed" or source.get("sky_edge_exclusion_required")
            or suggested or region
            or source.get("calibration_sky_region") is not None
        ):
            changes["sky_edge_exclusion_required"] = True
    elif source.get("sky_edge_exclusion_required"):
        changes["sky_edge_exclusion_required"] = False
    return changes


def changed_purposes(before, after, backend):
    if any(before.get(key) != after.get(key) for key in (*_ROLE_INPUTS, "astrometry")):
        return {purpose for purpose in PURPOSES if backend.enabled(after, purpose)}
    return set()


def merge_processing(project, patches, kind, project_patch):
    fields = _RESULT_FIELDS[kind]
    sources = [
        {**source, **{key: patch[key] for key in fields if key in patch}}
        if (patch := patches.get(source["id"])) else source
        for source in project["sources"]
    ]
    return {**project, "sources": sources, **project_patch}


def preparation_inputs_digest(project, backend, *, legacy=False):
    keys = (
        "id", "path", "original_path", "content_role", "sky_edge_exclusion_required", "calibration_sky_region",
        "astrometry",
    )
    if legacy:
        keys += MANUAL_FIELDS
    sources = [
        {key: source.get(key) for key in keys if key != "original_path" or source.get(key)}
        for source in project["sources"] if backend.enabled(source, "base")
    ]
    preferences = geometry_preferences(project)
    bound = {"sources": sources, "geometry_preferences": preferences} if preferences else sources
    data = json.dumps(bound, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("ascii")).hexdigest()
