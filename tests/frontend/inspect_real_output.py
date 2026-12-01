"""Read-only, striped pixel checks and measured star matches for real deliveries.

Writes reports/previews only to a new evidence directory. No model fitting or
image registration is performed: star residuals evaluate the existing mapping.
"""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import tifffile


def stats(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return {"count": int(a.size), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "max": float(a.max())} if a.size else {"count": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-root", required=True, type=Path)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--delivery", required=True, type=Path)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--evidence", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.backend_root))
    from meteor_align.project import load_project_data
    from meteorcraft_ui.application.project_package import read_package

    args.evidence.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=args.evidence) as workspace:
        document = read_package(args.project, workspace)
        inspect_delivery(args, load_project_data(document, args.project.resolve().parent))


def inspect_delivery(args, project):
    from meteor_align.astrometry import mapping_factory
    from meteor_align.core import star_points
    from meteor_align.final_export import image_info
    from meteor_align.image_input import read_image
    from meteor_align.meteor_background import linear_to_srgb

    source = next(row for row in project["sources"] if row["id"] == args.source_id)
    paths = [args.delivery / name for name in
             ("01_全景底图.tif", "02_流星合并透明层.tif", "03_完整合成图.tif")]
    headers = []
    for path in paths:
        assert image_info(path, allow_alpha=True)[1] == "srgb"
        with tifffile.TiffFile(path) as file:
            page = file.pages[0]
            headers.append({"path": str(path), "shape": list(page.shape), "dtype": str(page.dtype),
                            "dpi": [list(page.tags[key].value) for key in ("XResolution", "YResolution")],
                            "resolution_unit": int(page.tags["ResolutionUnit"].value),
                            "extra_samples": list(map(int, page.extrasamples)), "icc": 34675 in page.tags})
            assert page.dtype == np.uint16 and page.shape[2] == 4
            assert tuple(map(int, page.extrasamples)) == (2,) and 34675 in page.tags
            assert int(page.tags["ResolutionUnit"].value) == 2
            assert all(page.tags[key].value[0] / page.tags[key].value[1] == 300
                       for key in ("XResolution", "YResolution"))
    assert len({tuple(row["shape"]) for row in headers}) == 1
    base, layer, composite = [tifffile.memmap(path, mode="r") for path in paths]
    adopted = read_image(project["reference"])
    _, encoding = image_info(project["reference"], allow_alpha=True)
    assert adopted.shape[:2] == base.shape[:2] and adopted.shape[2] in (3, 4)
    h, w = base.shape[:2]
    result = {"headers": headers, "adopted_encoding": encoding, "composite_max_error": 0,
              "adopted_base_max_error": 0, "outside_layer_max_error": 0,
              "adopted_alpha_max_error": 0,
              "transparent_rgb_nonzero": 0, "alpha_zero": 0, "alpha_soft": 0,
              "alpha_opaque": 0, "bbox": [w, h, -1, -1]}
    for top in range(0, h, 64):
        b, l, c, original = [array[top:top+64] for array in (base, layer, composite, adopted)]
        reference_alpha = original[:, :, 3] if original.shape[2] == 4 else np.full(b.shape[:2], 65535, np.uint16)
        expected_base = np.dstack((original[:, :, :3], reference_alpha))
        if encoding == "linear":
            expected_base[:, :, :3] = np.rint(linear_to_srgb(original[:, :, :3] / 65535) * 65535).clip(0, 65535).astype(np.uint16)
        result["adopted_base_max_error"] = max(result["adopted_base_max_error"], int(np.abs(b.astype(np.int32) - expected_base).max()))
        result["adopted_alpha_max_error"] = max(result["adopted_alpha_max_error"], int(np.abs(b[:, :, 3].astype(np.int32) - reference_alpha).max()))
        a, ba = l[:, :, 3].astype(float) / 65535, b[:, :, 3].astype(float) / 65535
        oa = a + ba * (1-a)
        numerator = b[:, :, :3] * ba[:, :, None] * (1-a[:, :, None]) + l[:, :, :3] * a[:, :, None]
        expected = np.divide(numerator, oa[:, :, None], out=np.zeros_like(numerator), where=oa[:, :, None] > 0)
        expected = np.dstack((np.rint(expected), np.rint(oa * 65535))).astype(np.int32)
        result["composite_max_error"] = max(result["composite_max_error"], int(np.abs(c.astype(np.int32) - expected).max()))
        outside = (a == 0) & (ba > 0)
        if outside.any():
            result["outside_layer_max_error"] = max(result["outside_layer_max_error"], int(np.abs(c[outside].astype(np.int32) - b[outside]).max()))
        result["transparent_rgb_nonzero"] += int(np.count_nonzero(l[:, :, :3][a == 0]))
        result["alpha_zero"] += int(np.count_nonzero(a == 0))
        result["alpha_soft"] += int(np.count_nonzero((a > 0) & (a < 1)))
        result["alpha_opaque"] += int(np.count_nonzero(a == 1))
        yy, xx = np.nonzero(a > 0)
        if xx.size:
            box = result["bbox"]
            result["bbox"] = [min(box[0], int(xx.min())), min(box[1], top+int(yy.min())),
                              max(box[2], int(xx.max())), max(box[3], top+int(yy.max()))]
    del original, adopted
    mapped = mapping_factory(project)(source)
    raw = read_image(source["path"])
    original_stars = star_points(raw)
    base_stars = star_points(base)
    def covered(points):
        flags = []
        for point in points:
            if not np.isfinite(point).all():
                flags.append(False)
                continue
            x, y = np.rint(point).astype(int)
            flags.append(8 <= x < w-8 and 8 <= y < h-8 and bool(np.all(base[y-8:y+9, x-8:x+9, 3] == 65535)))
        return np.asarray(flags, dtype=bool)
    base_stars = base_stars[covered(base_stars)]
    predicted = mapped.forward(original_stars)
    valid = covered(predicted)
    predicted = predicted[valid]
    result["stars"] = {"status": "unmeasured", "source_detected": len(original_stars),
                       "base_detected_valid_coverage": len(base_stars), "predicted_valid_coverage": len(predicted)}
    if len(predicted) and len(base_stars):
        distances, nearest = cKDTree(base_stars).query(predicted)
        # Mutual nearest pairs reduce mistaken matches in crowded star fields.
        _, reverse = cKDTree(predicted).query(base_stars)
        mutual = reverse[nearest] == np.arange(len(predicted))
        selected = mutual & (distances < 8)
        result["stars"] = {"source_detected": len(original_stars), "base_detected": len(base_stars),
                           "status": "measured" if selected.any() else "unmeasured", "match_fraction": float(selected.mean()),
                           "predicted_inside": len(predicted), "all_nearest_px": stats(distances),
                           "mutual_within_8px": stats(distances[selected]),
                           "pairs": [{"predicted": p.tolist(), "measured": q.tolist(), "error_px": float(d)}
                                     for p, q, d in zip(predicted[selected], base_stars[nearest[selected]], distances[selected])],
                           "scope": "independent star centroid matching, not a refitted transform; 8px pairing gate"}
    polygons = source.get("polygons", [])
    result["regions"] = []
    for polygon in polygons:
        points = np.asarray(polygon, dtype=float)
        target = mapped.forward(points)
        roundtrip = mapped.inverse(target)
        if not np.isfinite(target).all() or not np.isfinite(roundtrip).all():
            result["regions"].append({"status": "unmeasured", "reason": "nonfinite mapping"})
            continue
        result["regions"].append({"source_polygon": points.tolist(), "target_polygon": target.tolist(),
                                  "roundtrip_source_px": stats(np.linalg.norm(points-roundtrip, axis=1))})
        if len(points) == 4:
            # The accepted elongated rectangle is only a search corridor.
            # Locate the actual bright ridge independently in source and layer.
            alternatives = [np.array([(points[0]+points[3])/2, (points[1]+points[2])/2]),
                            np.array([(points[0]+points[1])/2, (points[2]+points[3])/2])]
            ends = max(alternatives, key=lambda value: np.linalg.norm(value[1]-value[0]))
            axis = ends[1]-ends[0]
            normal = np.array([-axis[1], axis[0]]) / np.linalg.norm(axis)
            offsets = np.arange(-48., 48.25, .25)
            profiles = []
            for fraction in (.15, .5, .85):
                center = ends[0] + fraction*axis
                coordinates = center + offsets[:, None]*normal
                mapped_points = mapped.forward(coordinates)
                if not np.isfinite(mapped_points).all():
                    profiles.append({"fraction": fraction, "status": "unmeasured", "reason": "nonfinite mapping"})
                    continue
                def sample(array, coords):
                    maps = coords.astype(np.float32)
                    return cv2.remap(array, maps[:, 0].reshape(1, -1), maps[:, 1].reshape(1, -1),
                                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).ravel().astype(float)
                original_profile = sample(raw[:, :, 1], coordinates)
                target_profile = sample(layer[:, :, 1], mapped_points)
                inside = np.array([cv2.pointPolygonTest(points.astype(np.float32), tuple(map(float, point)), False) >= 0
                                   for point in coordinates])
                support = inside & (sample(layer[:, :, 3], mapped_points) > 0)
                if not support.any():
                    profiles.append({"fraction": fraction, "status": "unmeasured", "reason": "no visible alpha support"})
                    continue
                left = int(np.where(support, original_profile, -np.inf).argmax())
                right = int(np.where(support, target_profile, -np.inf).argmax())
                valid_indices = np.flatnonzero(support)
                contrasts = [float(values[index]-np.median(values)) for values, index in
                             ((original_profile, left), (target_profile, right))]
                noises = [float(1.4826*np.median(np.abs(values-np.median(values))))
                          for values in (original_profile, target_profile)]
                reliable = (all(signal > max(1., 3*noise) for signal, noise in zip(contrasts, noises))
                            and left not in (valid_indices[0], valid_indices[-1])
                            and right not in (valid_indices[0], valid_indices[-1]))
                profiles.append({"fraction": fraction, "source_peak": coordinates[left].tolist(),
                                 "status": "measured" if reliable else "unmeasured", "peak_above_median": contrasts,
                                 "profile_noise_mad": noises, "scope": "local transverse ridge only; not endpoints",
                                 "expected_target": mapped_points[left].tolist(),
                                 "layer_peak": mapped_points[right].tolist(),
                                 "ridge_error_source_px": float(abs(offsets[left]-offsets[right])) if reliable else None,
                                 "ridge_error_target_px": float(np.linalg.norm(mapped_points[left]-mapped_points[right])) if reliable else None,
                                 "peak_at_search_boundary": left in (0, len(offsets)-1) or right in (0, len(offsets)-1),
                                 "source_profile": original_profile.tolist(), "layer_profile": target_profile.tolist()})
            result["regions"][-1]["ridge_profiles"] = profiles
    rgb = np.asarray(composite[::max(1, h//1000), ::max(1, h//1000), :3] / 257, dtype=np.uint8)
    Image.fromarray(rgb).save(args.evidence / "composite-overview.png")
    x0, y0, x1, y1 = result["bbox"]
    if x1 >= x0:
        # Shared coordinate crop at native pixels; no per-image stretch.
        cx, cy = (x0+x1)//2, (y0+y1)//2
        xa, ya, xb, yb = max(0, cx-256), max(0, cy-256), min(w, cx+256), min(h, cy+256)
        strips = [np.asarray(array[ya:yb, xa:xb, :3] / 257, dtype=np.uint8) for array in (base, layer, composite)]
        Image.fromarray(np.concatenate(strips, axis=1)).save(args.evidence / "base-layer-composite-100pct.png")
        Image.fromarray(np.asarray(layer[ya:yb, xa:xb, 3] / 257, dtype=np.uint8)).save(args.evidence / "alpha-100pct.png")
        result["crop"] = [xa, ya, xb, yb]
    result["pixel_checks_passed"] = (result["composite_max_error"] <= 1 and result["adopted_base_max_error"] <= 1
                                     and result["outside_layer_max_error"] == 0 and result["transparent_rgb_nonzero"] == 0
                                     and result["adopted_alpha_max_error"] == 0 and result["alpha_soft"] > 0 and result["alpha_zero"] > 0)
    (args.evidence / "quality.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("headers", "stars", "regions")}, ensure_ascii=False))
    print("stars:", json.dumps({k: v for k, v in result.get("stars", {}).items() if k != "pairs"}))
    print("ridge:", [[row.get("ridge_error_target_px") for row in region.get("ridge_profiles", [])]
                      for region in result["regions"]])
    assert result["pixel_checks_passed"], "Pixel contract failed; inspect quality.json"


if __name__ == "__main__":
    main()
