"""Offline diagnostic for a common rectilinear mapping on saved catalogue points.

Choose disjoint exposures with independently validated wide-field solutions in
one project group. Training uses only non-reserved HIP measurements. Controls
solve their own pose with the profile frozen, then compare the original and
shared models on identical existing reserved points. This trial does not verify
new star associations or modify project data. The output is always a new file.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from meteor_align.astrometry import bound_model, model_current
from meteor_align.batch_solver import frame_metadata
from meteor_align.catalog_solver import _wide_edge_quadrants, vectors
from meteor_align.wide_profile import compatible_optics, not_same_source, optical_identity, wide_validated


def load_frame(item):
    path = item['path']
    record = item['astrometry']
    model = bound_model(record, path)
    if (not wide_validated(record)
            or sorted(record['validation']['edge_expected_quadrants']) != [0, 1, 2, 3]
            or model.fit_metadata.get('solver') != 'wide_catalog_v1'
            or model.camera_calibration_profile.base_projection_type != 'rectilinear'):
        raise ValueError(f"{item['id']} needs a current rectilinear catalogue model with four verified quarters")
    region = record.get('sky_region')
    if (record.get('region_input') != item.get('calibration_sky_region')
            or item.get('content_role') not in ('sky', 'mixed')
            or (item.get('content_role') == 'mixed' and not region)
            or (region and (region.get('source_signature') != record['image_signature']
                            or not region.get('mask_sha256')))):
        raise ValueError(f"{item['id']} lacks a bound trusted sky region")
    optics = optical_identity(path, frame_metadata(path))
    if not model_current(record, path):
        raise ValueError(f"{item['id']} changed while reading its optical signature")
    return model, optics


def measured_pairs(item, size, *, heldout):
    result = {}
    for pair in item['astrometry']['payload']['fit_pairs']:
        if pair.get('heldout') is not heldout:
            continue
        hip = pair['hip']
        if not isinstance(hip, int) or hip <= 0 or (hip % 4 == 0) != heldout or hip in result:
            raise ValueError(f"{item['id']} has inconsistent HIP assignment")
        sky = np.asarray(pair['icrs_deg'], dtype=float)
        pixel = np.asarray(pair['pixel'], dtype=float)
        if (sky.shape != (2,) or not np.isfinite(sky).all() or abs(sky[1]) > 90
                or pixel.shape != (2,) or not np.isfinite(pixel).all()
                or (pixel < 0).any() or (pixel >= size).any()):
            raise ValueError(f"{item['id']} has invalid saved catalogue measurements")
        result[hip] = sky, pixel
    count = item['astrometry']['validation']['heldout' if heldout else 'fit']
    if len(result) != count or count < (12 if heldout else 30):
        raise ValueError(f"{item['id']} lacks the required saved catalogue measurements")
    return tuple(np.stack(points) for points in zip(*result.values()))


def fit_profile(training):
    from meteoralign.alignment.interpolation import _thin_plate_spline_kernel as kernel
    from meteoralign.camera_calibration import CameraCalibrationProfile

    models = [model for _, model in training]
    profiles = [model.camera_calibration_profile for model in models]
    rotations = np.stack([model.frame_pose.icrs_to_camera for model in models])
    if len(set(np.sign(np.linalg.det(rotations)))) != 1:
        raise ValueError("Training poses have inconsistent handedness")
    axis_separation = np.rad2deg(2 * np.arcsin(np.clip(pdist(rotations[:, 2, :]) / 2, 0, 1)))
    if np.max(axis_separation) < 15 or (axis_separation >= 10).sum() < len(training) - 1:
        raise ValueError("Training frames lack distinct sky directions")

    size = (profiles[0].image_width_px, profiles[0].image_height_px)
    center = np.asarray(size) / 2
    data = [measured_pairs(item, size, heldout=False) for item, _ in training]
    pixels = [pixel for _, pixel in data]
    union = (np.concatenate(pixels) / size).astype(np.float32)
    footprint = cv2.contourArea(cv2.convexHull(union))
    edge_frames = np.array([np.bincount(q[q >= 0], minlength=4)
                            for q in (_wide_edge_quadrants(pixel, size) for pixel in pixels)])
    if footprint < .65 or (edge_frames.sum(axis=0) < 30).any() or ((edge_frames >= 5).sum(axis=0) < 2).any():
        raise ValueError("Training exposures do not independently cover all sensor quarters")

    xx, yy = np.meshgrid(np.linspace(-.5, .5, 5), np.linspace(-.5, .5, 5))
    anchors = np.column_stack((xx.ravel(), yy.ravel()))
    # Enforce zero constant and first moments. Keep the explicit affine correction
    # fixed to zero so that translations and isotropic scale do not duplicate fit parameters.
    coefficient_basis = null_space(np.column_stack((np.ones(len(anchors)), anchors)).T)
    coefficient_count = coefficient_basis.shape[1]
    initial_focal = float(np.median([profile.scale_x_px for profile in profiles]))
    camera_vectors = [vectors(sky) @ rotation.T for (sky, _), rotation in zip(data, rotations)]

    frame_weights = []
    for pixel in pixels:
        cell = np.minimum(np.floor(pixel / size * 3).astype(int), 2)
        flat = cell[:, 0] + 3 * cell[:, 1]
        count = np.bincount(flat, minlength=9)
        # Equal exposure totals, with half of each exposure's weight balanced over
        # occupied sensor cells and half proportional to observation count.
        weight = .5 / len(pixel) + .5 / (np.count_nonzero(count) * count[flat])
        frame_weights.append(np.sqrt(weight * len(union) / len(training))[:, None])

    def predict(params):
        focal = initial_focal * params[0]
        coefficients = coefficient_basis @ params[1:1 + 2 * coefficient_count].reshape(-1, 2)
        deltas = Rotation.from_rotvec(params[1 + 2 * coefficient_count:].reshape(-1, 3)).as_matrix()
        for camera, delta in zip(camera_vectors, deltas):
            rays = camera @ delta.T
            ideal = center + focal * rays[:, :2] * [1, -1] / rays[:, 2, None]
            yield ideal + kernel((ideal - center) / size, anchors) @ coefficients

    def residual(params):
        errors = []
        for predicted, measured, weights in zip(predict(params), pixels, frame_weights):
            delta = predicted - measured
            squared_scaled_distance = np.sum((delta / 2.) ** 2, axis=1, keepdims=True)
            # This residual yields an isotropic soft-L1 loss with a uniform 2 px
            # scale before applying the per-exposure and sensor-area weights.
            robust = np.sqrt(2 / (1 + np.sqrt(1 + squared_scaled_distance)))
            errors.append((delta * robust * weights).ravel())
        return np.concatenate(errors)

    setup = np.zeros(1 + 2 * coefficient_count + 3 * len(training))
    setup[0] = 1
    low = np.r_[.75, np.full(2 * coefficient_count, -np.inf), np.full(3 * len(training), -.12)]
    high = np.r_[1.25, np.full(2 * coefficient_count, np.inf), np.full(3 * len(training), .12)]
    result = least_squares(residual, setup, bounds=(low, high), x_scale='jac',
                           max_nfev=80)
    if not result.success or result.active_mask.any():
        raise ValueError(f"Shared fit failed to converge within physical bounds: {result.message}")
    normalized_jacobian = result.jac / np.maximum(np.linalg.norm(result.jac, axis=0), 1e-12)
    singular = np.linalg.svd(normalized_jacobian, compute_uv=False)
    singular_ratio = float(singular[-1] / singular[0])
    if singular_ratio < 1e-4:
        raise ValueError(f"Shared fit is unidentifiable: normalized Jacobian ratio {singular_ratio:.6g}")
    focal = initial_focal * result.x[0]
    weights_x, weights_y = (coefficient_basis @ result.x[1:1 + 2 * coefficient_count].reshape(-1, 2)).T
    profile = CameraCalibrationProfile(
        *size, 'rectilinear', *center, focal, focal,
        residual_origin_x_px=center[0], residual_origin_y_px=center[1],
        residual_scale_x_px=size[0], residual_scale_y_px=size[1],
        residual_anchor_points=anchors, residual_tps_weights_x=weights_x, residual_tps_weights_y=weights_y,
        residual_tps_affine_x=np.zeros(3), residual_tps_affine_y=np.zeros(3),
        residual_soft_constraint_count=len(union),
    )
    if not all(model_current(item['astrometry'], item['path']) for item, _ in training):
        raise ValueError("A source changed during the shared fit")
    # Exercise the serializable representation used by the regular fixed-profile solver.
    profile = CameraCalibrationProfile.from_json_payload(profile.to_json_payload())
    gx, gy = np.meshgrid(np.linspace(0, size[0] - 1, 41), np.linspace(0, size[1] - 1, 41))
    grid = np.column_stack((gx.ravel(), gy.ravel()))
    rays = profile.pixel_to_camera_ray_points(grid)
    back = profile.camera_ray_to_pixel_points(rays)
    errors = np.linalg.norm(back - grid, axis=1)
    if not np.isfinite(errors).all() or errors.max() > 2:
        raise ValueError("Shared profile fails full-sensor forward/inverse mapping")
    tangent = (rays[:, :2] / rays[:, 2, None] * [1, -1]).reshape(gx.shape + (2,))
    dx = np.diff(tangent, axis=1)[:-1]
    dy = np.diff(tangent, axis=0)[:, :-1]
    determinants = dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0]
    if not np.all(determinants > 0):
        raise ValueError("Shared profile changes orientation within the sensor")

    train_errors = [np.linalg.norm(predicted - measured, axis=1)
                    for predicted, measured in zip(predict(result.x), pixels)]
    details = dict(
        focal_px=float(focal), sigma_min_over_max=singular_ratio, parameters=len(result.x),
        evaluations=result.nfev, normalized_convex_hull=footprint, edge_counts_per_frame=edge_frames.tolist(),
        minimum_separation_deg=float(axis_separation.min()), maximum_separation_deg=float(axis_separation.max()),
        roundtrip_max_px=float(errors.max()), minimum_cell_determinant=float(determinants.min()),
        frames=[dict(id=item['id'], fit=len(error), train_p95_px=float(np.percentile(error, 95)))
                for (item, _), error in zip(training, train_errors)],
    )
    return profile, details


def heldout_metrics(predict, sky, pixels, size):
    error = np.linalg.norm(predict(sky) - pixels, axis=1)
    groups = _wide_edge_quadrants(pixels, size)
    quadrant_counts = np.bincount(groups[groups >= 0], minlength=4)
    finite = np.isfinite(error).all()
    p95 = float(np.percentile(error, 95)) if finite else None
    maximum = float(error.max()) if finite else None
    return dict(count=len(error), p95_px=p95, max_px=maximum, edge_holdouts=quadrant_counts.tolist(),
                passed=bool(finite and p95 <= 3 and maximum <= 8 and quadrant_counts.sum() >= 12
                            and (quadrant_counts > 0).all()))


def check_control(item, model, profile, handedness):
    from meteoralign.source_model import fit_source_astrometric_model_with_fixed_profile

    size = (profile.image_width_px, profile.image_height_px)
    train_sky, train_pixels = measured_pairs(item, size, heldout=False)
    rays = profile.pixel_to_camera_ray_points(train_pixels)
    if not np.isfinite(rays).all():
        raise ValueError(f"{item['id']} contains invalid inverse profile rays")
    # A camera coordinate convention can be left-handed. Keep the convention
    # from the training exposures, while deriving this pose only from local training.
    u, _, vt = np.linalg.svd(rays.T @ vectors(train_sky))
    initial = u @ np.diag([1., 1., handedness * np.sign(np.linalg.det(u @ vt))]) @ vt
    pose = fit_source_astrometric_model_with_fixed_profile(train_sky, train_pixels, size, profile,
                                                           initial_rotation_matrix=initial)
    frame = pose.to_frame_astrometric_model()
    diagnostics = frame.diagnostics
    sky, pixels = measured_pairs(item, size, heldout=True)
    original = heldout_metrics(model.sky_to_pixel_points, sky, pixels, size)
    shared = heldout_metrics(pose.direction_to_pixel_points, sky, pixels, size)
    if not model_current(item['astrometry'], item['path']):
        raise ValueError(f"{item['id']} changed during control evaluation")
    selected = diagnostics['fixed_profile_pose_solver_selected_initial']
    converged = next(row['optimizer_converged'] for row in diagnostics['fixed_profile_pose_solver_candidates']
                     if row['source'] == selected)
    pose_hand = float(np.sign(np.linalg.det(frame.frame_pose.icrs_to_camera)))
    shared['passed'] = (shared['passed'] and converged and pose_hand == handedness
                        and not diagnostics['frame_local_residual_enabled'])
    return dict(id=item['id'], original=original, shared=shared, pose_initial=selected,
                pose_converged=converged, pose_handedness=pose_hand,
                pose_training_rms_px=diagnostics['fixed_profile_pose_solver_weighted_rms_px'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--train', nargs='+', required=True)
    parser.add_argument('--control', nargs='+', required=True)
    parser.add_argument('--frozen-report', type=Path, help="Reuse the exact profile of an earlier trial")
    args = parser.parse_args()
    requested = args.train + args.control
    if len(args.train) < 3 or len(args.control) < 2 or len(set(requested)) != len(requested):
        parser.error("Choose at least three training and two distinct control exposures")
    project_bytes = args.project.read_bytes()
    sources = json.loads(project_bytes.decode('utf-8-sig'))['sources']
    items = {item['id']: item for item in sources if item['id'] in requested}
    if set(items) != set(requested):
        parser.error("Requested exposure is absent from the project")
    group = items[args.train[0]].get('group_id') or 'ungrouped'
    if any((item.get('group_id') or 'ungrouped') != group or not item.get('enabled', True)
           for item in items.values()):
        parser.error("All exposures must be enabled and from the same project group")
    for index, item_id in enumerate(requested):
        for other_id in requested[:index]:
            if not not_same_source(items[item_id], items[other_id]):
                parser.error("Each exposure must bind a different original and working TIFF")
    report = dict(project=str(args.project.resolve()), project_sha256=hashlib.sha256(project_bytes).hexdigest(),
                  train=args.train, control=args.control, group=group, inputs=[])
    with args.report.open('x', encoding='utf-8') as handle:
        try:
            training = []
            identity = None
            for item_id in args.train:
                item = items[item_id]
                model, optics = load_frame(item)
                if identity is not None and not compatible_optics(identity, optics):
                    raise ValueError(f"{item_id} differs in lens, camera or TIFF processing")
                identity = optics
                training.append((item, model))
                report['inputs'].append(dict(id=item_id, image_signature=item['astrometry']['image_signature'],
                                             sky_region=item['astrometry'].get('sky_region')))
            handedness = {float(np.sign(np.linalg.det(model.frame_pose.icrs_to_camera))) for _, model in training}
            if len(handedness) != 1:
                raise ValueError("Training pose conventions disagree")
            report['handedness'] = handedness.pop()
            if args.frozen_report is None:
                profile, report['fit'] = fit_profile(training)
                report['profile'] = profile.to_json_payload()
            else:
                from meteoralign.camera_calibration import CameraCalibrationProfile

                frozen_bytes = args.frozen_report.read_bytes()
                frozen = json.loads(frozen_bytes.decode('utf-8-sig'))
                if (frozen['project'] != report['project'] or frozen['train'] != args.train
                        or frozen['control'] != args.control
                        or frozen.get('project_sha256', report['project_sha256']) != report['project_sha256']):
                    raise ValueError("The frozen report uses a different project or exposure split")
                report['frozen_report_sha256'] = hashlib.sha256(frozen_bytes).hexdigest()
                report['fit'] = frozen['fit']
                report['profile'] = frozen['profile']
                profile = CameraCalibrationProfile.from_json_payload(report['profile'])
            report['controls'] = []
            for item_id in args.control:
                item = items[item_id]
                model, optics = load_frame(item)
                if not compatible_optics(identity, optics):
                    raise ValueError(f"{item_id} differs in lens, camera or TIFF processing")
                report['inputs'].append(dict(id=item_id, image_signature=item['astrometry']['image_signature'],
                                             sky_region=item['astrometry'].get('sky_region')))
                report['controls'].append(check_control(item, model, profile, report['handedness']))
            report['passed'] = all(control['original']['passed'] and control['shared']['passed']
                                   for control in report['controls'])
        except (OSError, ValueError, KeyError, TypeError, np.linalg.LinAlgError) as error:
            report.update(passed=False, error=str(error))
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
    return 0 if report['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
