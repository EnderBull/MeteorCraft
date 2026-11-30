"""Separate only compact detail jointly measured in two sky observations."""

import cv2
import numpy as np
from scipy.ndimage import binary_propagation, maximum_filter


_NEIGHBOURS = np.ones((3, 3), np.uint8)
_PHASE_OFFSETS = tuple(offset for offset in range(-18, 19) if abs(offset) >= 6)


def _phase_background(image, curves, support):
    """Sample other columns at the same phase of the nearest measured line."""
    height, width = support.shape
    background = np.empty_like(image)
    measured = np.empty_like(support)
    source_support = support.astype(np.uint8)
    for start in range(0, height, 32):
        stop = min(start + 32, height)
        rows, columns = np.mgrid[start:stop, :width].astype(np.float32)
        phases = rows[None, ...] - curves[:, None, :]
        nearest = np.abs(phases).argmin(0)[None, ...]
        phase = np.take_along_axis(phases, nearest, axis=0)[0]
        near_line = np.abs(phase) <= 5
        shape = (len(_PHASE_OFFSETS), stop - start, width, 3)
        samples = np.empty(shape, np.float32)
        for index, offset in enumerate(_PHASE_OFFSETS):
            target_x = columns + offset
            target_curves = curves[:, target_x[0].clip(0, width - 1).astype(int)][:, None, :]
            target_curve = np.take_along_axis(target_curves, nearest, axis=0)[0]
            target_y = np.where(near_line, target_curve + phase, rows)
            other_phases = target_y[None, ...] - target_curves
            other_line = (np.abs(other_phases) < 4.2) & (np.abs(other_phases - phases) > 1.25)
            valid = ((target_x >= 0) & (target_x < width) & (target_y >= 0) & (target_y <= height - 1)
                     & ~other_line.any(0))
            valid &= cv2.remap(source_support, target_x, target_y, cv2.INTER_NEAREST).astype(bool)
            sampled = cv2.remap(image, target_x, target_y, cv2.INTER_LINEAR)
            samples[index] = np.where(valid[..., None], sampled, np.nan)

        supported = np.isfinite(samples[..., 0]).sum(0) >= 7
        # The fallback keeps the estimate finite and is excluded by the caller.
        samples[0, ~supported] = image[start:stop][~supported]
        background[start:stop] = np.nanmedian(samples, axis=0)
        measured[start:stop] = supported
    return background, measured


def _observed_peaks(image, visible, curves):
    reference, measured = _phase_background(image, curves, visible)
    grey = image.mean(2)
    residual = grey - reference.mean(2)
    compact = grey - cv2.GaussianBlur(grey, (0, 0), 1.4)
    valid = visible & measured
    peaks = valid & (residual >= 900) & (compact >= 550)
    peaks &= residual == maximum_filter(residual, size=3)
    return residual, peaks, valid


def preserve(original, corrected, support, observations, true_rows, ghost_rows, affected):
    """Reapply the original rendered residual only at jointly observed samples."""
    first, second = [_observed_peaks(image, visible, ghost_rows) for image, visible in observations]
    residual_a, peaks_a, visible_a = first
    residual_b, peaks_b, visible_b = second
    footprint = np.ones((9, 9), np.uint8)
    near_change = cv2.dilate(affected.astype(np.uint8), footprint).astype(bool)
    potential = visible_a & visible_b & near_change
    potential &= cv2.dilate(peaks_a.astype(np.uint8), _NEIGHBOURS).astype(bool)
    potential &= cv2.dilate(peaks_b.astype(np.uint8), _NEIGHBOURS).astype(bool)
    strength = np.minimum(residual_a, residual_b)
    centers = potential & (strength > 800) & (strength == maximum_filter(strength, size=5))
    if not centers.any():
        return 0

    before, observed_before = _phase_background(original, ghost_rows, support)
    after, observed_after = _phase_background(corrected, true_rows, support)
    residual = original - before
    verified = (visible_a & visible_b & observed_before & observed_after
                & (residual_a > 220) & (residual_b > 220) & (residual.mean(2) > 250))
    weights = np.zeros_like(original[..., 0])
    dy, dx = np.mgrid[-4:5, -4:5]
    distance = np.hypot(dx, dy)
    core_area = distance <= 3.65
    taper = np.clip((3.85 - distance) * 1.7, 0, 1).astype(np.float32)
    height, width = weights.shape
    for row, col in zip(*np.nonzero(centers)):
        if not (4 <= row < height - 4 and 4 <= col < width - 4):
            continue
        roi = np.s_[row - 4:row + 5, col - 4:col + 5]
        measured = verified[roi]
        if not measured[4, 4]:
            continue
        seed = np.zeros_like(measured)
        seed[4, 4] = True
        connected = binary_propagation(seed, mask=measured & core_area, structure=_NEIGHBOURS)
        if np.count_nonzero(connected) >= 2:
            np.maximum(weights[roi], taper * connected * affected[roi], out=weights[roi])

    selected = weights > 0
    desired = after[selected] + residual[selected]
    actual = corrected[selected]
    recovered = actual + (desired - actual) * weights[selected, None]
    np.minimum(recovered, 65534, out=recovered)
    np.copyto(recovered, original[selected], where=original[selected] >= 65535)
    corrected[selected] = recovered
    return int(np.count_nonzero(selected))
