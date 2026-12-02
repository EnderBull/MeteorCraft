"""Match disjoint stellar neighborhoods and measure centroids in native pixels."""
import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .ha_image import _alpha, _channel, _check, _open, ha_size
from .performance import workers


def _patch(image, x, y, w, h):
    height, width = image.shape[:2]
    if x < 0 or y < 0 or x+w > width or y+h > height:
        return None
    region = image[y:y+h, x:x+w]
    alpha = _alpha(region)
    if alpha is not None and not np.all(alpha):
        return None
    return _channel(region).astype(np.float32)


def _contrast(pixels):
    narrow = cv2.GaussianBlur(pixels, (0, 0), 1)
    broad = cv2.GaussianBlur(pixels, (0, 0), 6)
    return np.sqrt(np.maximum(narrow - broad, 0))


def _centroid(image, pos, radius):
    x, y = np.rint(pos).astype(int)
    edge = radius + 7
    crop = _patch(image, x-edge, y-edge, 2*edge+1, 2*edge+1)
    if crop is None:
        return None
    peaks = _contrast(crop)[7:-7, 7:-7]
    py, px = np.unravel_index(peaks.argmax(), peaks.shape)
    cut = crop[py+2:py+13, px+2:px+13]
    weights = np.maximum(cut - np.percentile(cut, 35), 0)
    total = weights.sum()
    if not total:
        return None
    coords = np.arange(11)
    return np.array([x-edge+px+2 + weights.sum(0) @ coords / total,
                     y-edge+py+2 + weights.sum(1) @ coords / total])


def _unique_peak(field, template):
    corr = cv2.matchTemplate(field, template, cv2.TM_CCOEFF_NORMED)
    y, x = np.unravel_index(corr.argmax(), corr.shape)
    yy, xx = np.ogrid[:corr.shape[0], :corr.shape[1]]
    rivals = (yy-y)**2 + (xx-x)**2 > 36
    if corr[y, x] < .31 or corr[y, x] - corr[rivals].max() < .11:
        return None
    return np.array([x, y])


def _verify(source, target, c, projected, grid):
    center, step_x, step_y = projected
    jac = np.stack([step_x-center, step_y-center])
    if not np.all(np.isfinite(jac)) or np.abs(jac).max() > 8:
        return None
    gx, gy = grid
    mx = center[0] + gx*jac[0, 0] + gy*jac[1, 0]
    my = center[1] + gx*jac[0, 1] + gy*jac[1, 1]
    if mx.min() < 0 or my.min() < 0 or mx.max()+1 >= target.shape[1] or my.max()+1 >= target.shape[0]:
        return None
    tx, ty = int(mx.min()), int(my.min())
    w, h = int(mx.max())-tx+2, int(my.max())-ty+2
    if w*h > 2_000_000:
        return None
    region = _patch(target, tx, ty, w, h)
    sx, sy = np.floor(c).astype(int)
    native = _patch(source, sx-98, sy-98, 198, 198)
    if region is None or native is None:
        return None
    target_field = _contrast(cv2.remap(region, (mx-tx).astype('f'), (my-ty).astype('f'), cv2.INTER_LINEAR))
    source_field = _contrast(cv2.getRectSubPix(native, (191, 191), tuple(98 + c % 1)))
    offsets = []
    for lo, hi in ((0, 51), (78, 129)):
        neighborhood = source_field[31+lo:31+hi, 31:160]
        peak = _unique_peak(target_field[lo:hi+62], neighborhood)
        if peak is None:
            return None
        x, y = peak
        reverse = _unique_peak(source_field[lo:hi+62], target_field[y+lo:y+hi, x:x+129])
        if reverse is None or np.linalg.norm(reverse-31) > 2.8:
            return None
        offsets.append(peak-31)
    if np.linalg.norm(offsets[0]-offsets[1]) > 2.8:
        return None
    expected = center + np.mean(offsets, axis=0) @ jac
    observed = _centroid(target, expected, 5)
    if observed is not None and np.linalg.norm(observed-expected) <= 4:
        return observed
    return None


def _corrected_prediction(predict, points, matches, size):
    """Use confirmed training centroids to aim the next neighborhood search."""
    if len(points) < 30:
        return None
    scale = np.asarray(size, dtype=float)

    def basis(xy):
        x, y = (np.asarray(xy) / scale * 2 - 1).T
        return np.column_stack([np.ones(len(x)), x, y, x*x, x*y, y*y, x**3, x*x*y, x*y*y, y**3])

    design = basis(points)
    residual = np.asarray(matches) - predict(np.asarray(points))
    coeff, _, rank, singular = np.linalg.lstsq(design, residual, rcond=None)
    if rank < 10 or singular[0] > 500 * singular[-1]:
        return None
    return lambda xy: predict(xy) + basis(xy) @ coeff


def verified_pairs(source_path, target_path, predict, seed_points, cancelled, expand=False):
    """Return native training and held-out pairs, excluding coarse-fit source stars."""
    train_a, train_b, hold_a, hold_b = groups = ([], [], [], [])
    seeds = np.asarray(seed_points, dtype=float).reshape(-1, 2)
    seeds = cKDTree(seeds[np.isfinite(seeds).all(axis=1)])
    gy, gx = np.mgrid[-95:96, -95:96].astype('f')
    _check(cancelled)
    if min(ha_size(source_path)) <= 330:
        return tuple(np.empty((0, 2), dtype=float) for _ in groups)
    with ExitStack() as stack:
        source, _ = stack.enter_context(_open(source_path, 'ha'))
        target, _ = stack.enter_context(_open(target_path, 'ha'))
        # Size for the largest permitted window. Leave process-wide OpenCV
        # settings alone, as other desktop jobs may run at the same time.
        count = workers(bytes_per_job=64*1024**2, limit=6)
        ordered = stack.enter_context(ThreadPoolExecutor(max_workers=count)).map if count > 1 else map
        h, w = source.shape[:2]
        spacing = max(90, math.ceil(math.sqrt(w*h / 2000)))
        radius = min(70, (spacing-28)//2)
        offsets = np.array([[0, 0], [1, 0], [0, 1]])

        def source_row(entry):
            row, y = entry
            cells = []
            for col, x in enumerate(range(165, w-165, spacing)):
                _check(cancelled)
                # Keep star search windows disjoint, including centroid refinement.
                tile = _patch(source, x-radius, y-radius, 2*radius+1, 2*radius+1)
                if tile is None:
                    continue
                signal = _contrast(tile)
                iy, ix = np.unravel_index(signal.argmax(), signal.shape)
                c = _centroid(source, (x-radius+ix, y-radius+iy), 3)
                if c is not None:
                    cells.append((c, (row+2*col) % 4 == 0))
            if cells:
                distances = seeds.query([c for c, _ in cells])[0]
                cells = [cell for cell, distance in zip(cells, distances) if distance >= 20]
            return cells

        def verify_batch(cells, projection):
            if not cells:
                return []
            results = []
            for c, held in cells:
                _check(cancelled)
                positions = projection(c + offsets)
                results.append((c, held, _verify(source, target, c, positions, (gx, gy))))
            return results

        def record(batches):
            pending = []
            for batch in batches:
                for c, held, observed in batch:
                    if observed is None:
                        if expand:
                            pending.append((c, held))
                    elif held:
                        hold_a.append(c)
                        hold_b.append(observed)
                    else:
                        train_a.append(c)
                        train_b.append(observed)
            return pending

        def verify_row(entry):
            return verify_batch(source_row(entry), predict)

        rows = enumerate(range(165, h-165, spacing))
        pending = record(ordered(verify_row, rows))
        # Search the unmatched windows only. The reserved cells never inform a fit.
        for _ in range(2):
            if not pending:
                break
            if train_a:
                training = np.asarray(train_a)
                counts, _, _ = np.histogram2d(training[:, 0], training[:, 1], bins=4,
                                               range=((0, w), (0, h)))
                if counts.min() >= 4:
                    break
            refined = _corrected_prediction(predict, train_a, train_b, (w, h))
            if refined is None:
                break
            previous = len(train_a)
            batches = (pending[start:start+32] for start in range(0, len(pending), 32))
            pending = record(ordered(lambda cells: verify_batch(cells, refined), batches))
            if len(train_a) == previous:
                break
    return tuple(np.asarray(points, dtype=float).reshape(-1, 2) for points in groups)
