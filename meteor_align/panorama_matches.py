"""Match proxy control points and refine weak overlaps on original panorama photos."""
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from threading import Event

import cv2
import numpy as np
import tifffile

from .panorama_control_geometry import (
    ControlGeometry, control_groups, control_rows, image_sizes, load_control_geometry,
)

_PROXY_EDGE = 1600
_MINIMUM_NEIGHBORS = 2
_MAX_ORIGINAL_SUPPLEMENTS = 4


@dataclass
class PreparedControls:
    raw: dict
    geometry: ControlGeometry | None


@dataclass
class _ProxyFeatures:
    xy: np.ndarray
    descriptors: np.ndarray
    tree: object
    scale: np.ndarray


class _Originals:
    """Bound retained luminance planes, including for projects larger than RAM."""

    def __init__(self, paths):
        self.paths = paths
        self.planes = OrderedDict()
        self.bytes = 0

    def get(self, index):
        if index in self.planes:
            self.planes.move_to_end(index)
            return self.planes[index]
        with tifffile.TiffFile(self.paths[index]) as source:
            image = source.pages[0].asarray()
        gray = cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2GRAY)
        del image
        scale = _PROXY_EDGE / max(gray.shape)
        proxy = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        low, high = np.percentile(proxy, [1, 99.8])
        gain = 240 / max(high - low, 1)
        # Match the luminance response used for the reviewed star-field samples.
        plane = cv2.convertScaleAbs(gray, alpha=gain, beta=-low * gain)
        while self.planes and self.bytes + plane.nbytes > 1_200_000_000:
            self.bytes -= self.planes.popitem(last=False)[1].nbytes
        self.planes[index] = plane
        self.bytes += plane.nbytes
        return plane


def _proxy_features(originals, check, progress):
    features = []
    sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=.012)
    for index in range(len(originals.paths)):
        check()
        progress(f'提取匹配缩略图特征 · {index + 1}/{len(originals.paths)} 张')
        plane = originals.get(index)
        height, width = plane.shape
        ratio = _PROXY_EDGE / max(width, height)
        shape = (max(1, round(width * ratio)), max(1, round(height * ratio)))
        proxy = cv2.resize(plane, shape, interpolation=cv2.INTER_AREA)
        keypoints, descriptors = sift.detectAndCompute(proxy, None)
        if descriptors is None:
            features.append(None)
            continue
        descriptors = np.sqrt(descriptors / np.maximum(descriptors.sum(axis=1, keepdims=True), 1))
        xy = np.array([point.pt for point in keypoints], dtype=np.float32)
        tree = cv2.flann_Index(descriptors, dict(algorithm=1, trees=4))
        features.append(_ProxyFeatures(xy, descriptors, tree, np.array([width, height]) / shape))
    return features


def _candidate(features, pair, ratio, checks, minimum):
    left, right = (features[index] for index in pair)
    if left is None or right is None or len(right.xy) < 2:
        return None
    indices, distances = right.tree.knnSearch(left.descriptors, 2, params=dict(checks=checks))
    scores = distances[:, 0] / np.maximum(distances[:, 1], 1e-12)
    chosen = np.flatnonzero(scores < ratio * ratio)
    chosen = chosen[np.argsort(scores[chosen])]
    _, unique = np.unique(indices[chosen, 0], return_index=True)
    chosen = chosen[np.sort(unique)]
    if len(chosen) < minimum:
        return None
    points = np.c_[left.xy[chosen], right.xy[indices[chosen, 0]]]
    _, mask = cv2.findHomography(points[:, :2], points[:, 2:], cv2.USAC_PROSAC,
                                 ransacReprojThreshold=3.0, maxIters=750, confidence=.995)
    if mask is None or np.count_nonzero(mask) < minimum:
        return None
    valid = mask.ravel().astype(bool)
    points = points[valid]
    if any(cv2.contourArea(cv2.convexHull(np.ascontiguousarray(xy))) < 600
           for xy in (points[:, :2], points[:, 2:])):
        return None
    # Points are sorted by descriptor quality. Limit support from a single textured cell.
    cells = Counter()
    selected = []
    for point in points[np.argsort(scores[chosen][valid])]:
        cell = tuple((point[:2] // 150).astype(int))
        if cells[cell] < 3:
            cells[cell] += 1
            selected.append(point)
        if len(selected) == 54:
            break
    if len(selected) < minimum:
        return None
    scales = np.concatenate((left.scale, right.scale))
    return (np.asarray(selected) + .5) * scales - .5


def _candidate_groups(features, pairs, check, progress, *, supplement=False):
    parameters = (.88, 48, 7) if supplement else (.80, 24, 8)
    groups = {}
    if len(pairs) >= 80:
        by_target = {}
        for pair in pairs:
            by_target.setdefault(pair[1], []).append(pair)

        def scan(batch):
            matches = {}
            for pair in batch:
                check()
                points = _candidate(features, pair, *parameters)
                if points is not None:
                    matches[pair] = points
            return matches

        # Each FLANN index is queried by one worker. Restore serial pair order for fitting.
        batches = list(by_target.values())
        stage = '补搜弱连接' if supplement else '快速缩略图匹配'
        done = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            for batch, found in zip(batches, pool.map(scan, batches)):
                groups.update(found)
                done += len(batch)
                progress(f'{stage} · {done}/{len(pairs)} 对')
        return {pair: groups[pair] for pair in pairs if pair in groups}
    for number, pair in enumerate(pairs, 1):
        check()
        if number % 40 == 1:
            stage = '补搜弱连接' if supplement else '快速缩略图匹配'
            progress(f'{stage} · {number}/{len(pairs)} 对')
        points = _candidate(features, pair, *parameters)
        if points is not None:
            groups[pair] = points
    return groups


def _affine(points, index):
    point = points[index]
    near = np.argsort(np.linalg.norm(points[:, :2] - point[:2], axis=1))[1:11]
    if len(near) < 3:
        return None
    matrix, _ = cv2.estimateAffine2D(points[near, :2] - point[:2], points[near, 2:] - point[2:],
                                     ransacReprojThreshold=12)
    return matrix[:, :2] if matrix is not None else None


def _correlate(images, point, matrix, grid, smooth):
    src, dst = images
    x, y, X, Y = point
    gx, gy = grid
    tx = matrix[0, 0]*gx + matrix[0, 1]*gy + X
    ty = matrix[1, 0]*gx + matrix[1, 1]*gy + Y
    if not smooth and (tx.min() < 0 or tx.max() >= dst.shape[1] - 1
                       or ty.min() < 0 or ty.max() >= dst.shape[0] - 1):
        return None
    field = cv2.remap(dst, tx.astype('f'), ty.astype('f'), cv2.INTER_LINEAR)
    if smooth:
        patch = cv2.getRectSubPix(src, (97, 97), (x, y))
        patch = cv2.GaussianBlur(patch, (0, 0), 1.5)[25:72, 25:72]
        field = cv2.GaussianBlur(field, (0, 0), 1.5)
    else:
        patch = cv2.getRectSubPix(src, (25, 25), (x, y))
    response = cv2.matchTemplate(field, patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv2.minMaxLoc(response)
    if not (0 < u < 14 and 0 < v < 14 and score >= (.55 if smooth else .68) and patch.std() > 1):
        return None
    target = point[2:] + matrix @ np.array([u - 7, v - 7])
    return np.r_[point[:2], target]


def _weak_match(images, point, matrix, sift, matcher, grid):
    patches = []
    for image, (x, y) in zip(images, point.reshape(2, 2)):
        if not (50 < x < image.shape[1] - 50 and 50 < y < image.shape[0] - 50):
            return None
        patches.append(cv2.getRectSubPix(image, (97, 97), (x, y)))
    (ka, da), (kb, db) = [sift.detectAndCompute(patch, None) for patch in patches]
    choices = []
    if da is not None and db is not None and min(len(da), len(db)) >= 2:
        reverse = {a.queryIdx: a.trainIdx for a, b in matcher.knnMatch(db, da, k=2)
                   if a.distance < .86 * b.distance}
        for a, b in matcher.knnMatch(da, db, k=2):
            if a.distance >= .86 * b.distance or reverse.get(a.trainIdx) != a.queryIdx:
                continue
            u, v = np.array(ka[a.queryIdx].pt) - 48, np.array(kb[a.trainIdx].pt) - 48
            if np.linalg.norm(matrix @ u - v) <= 8:
                choices.append((np.linalg.norm(u) + a.distance * .025, u, v))
    if choices:
        _, u, v = min(choices, key=lambda entry: entry[0])
        return point + np.r_[u, v]
    return _correlate(images, point, matrix, grid, True)


def _refine(groups, originals, check, progress):
    axes = [np.arange(-radius, radius + 1, dtype=np.float32) for radius in (19, 30)]
    fine_grid, weak_grid = (np.meshgrid(axis, axis) for axis in axes)
    sift = cv2.SIFT_create(contrastThreshold=.012)
    matcher = cv2.BFMatcher()
    kept = {}
    for weak in (False, True):
        for number, (pair, candidates) in enumerate(groups.items(), 1):
            check()
            points = np.asarray(candidates)
            found = kept.setdefault(pair, [])
            if len(points) < (4 if weak else 5):
                continue
            if weak and len(found) >= max(10, len(points) * .65):
                continue
            if number % 20 == 1:
                progress(f'原片{"补配弱连接" if weak else "精配"} · {number}/{len(groups)} 对')
            images = [originals.get(i) for i in pair]
            for idx, point in enumerate(points):
                if weak and any(np.linalg.norm(q[:2] - point[:2]) < 12 for q in found):
                    continue
                matrix = _affine(points, idx)
                if matrix is None:
                    continue
                det = abs(np.linalg.det(matrix))
                if weak and .25 < det < 4:
                    match = _weak_match(images, point, matrix, sift, matcher, weak_grid)
                elif not weak and .35 < det < 3:
                    match = _correlate(images, point, matrix, fine_grid, False)
                else:
                    continue
                if match is not None:
                    found.append(match)
            if not weak:
                if len(found) < 5:
                    del kept[pair]
                else:
                    kept[pair] = [np.round(point, 5) for point in found]
    return [f'c n{i} N{j} x{x:.5f} y{y:.5f} X{X:.5f} Y{Y:.5f} t0'.encode()
            for (i, j), found in kept.items() if len(found) >= 5 for x, y, X, Y in found]


def _rough_input(project, refined, sizes, check):
    """Reduce only the temporary overlap probe on densely connected photo sets."""
    limit = 10
    degrees = Counter(index for pair in refined for index in pair)
    # Keep the original probe for small graphs, weakly supported images, or
    # projects where thinning would retain more than half the observations.
    if (len(refined) < 100 or any(degrees[i] < _MINIMUM_NEIGHBORS for i in range(len(sizes)))
            or sum(map(len, refined.values())) < 2 * sum(min(limit, len(p)) for p in refined.values())):
        return project

    selected = {}
    for pair, points in refined.items():
        check()
        if len(points) <= limit:
            selected[pair] = points
            continue
        # Spread support in both images. Start near the centroid, then take the
        # observation farthest from its nearest previously selected observation.
        coords = np.asarray(points) / sizes[list(pair)].ravel()
        index = int(np.argmin(np.sum((coords - coords.mean(axis=0)) ** 2, axis=1)))
        nearest = np.full(len(coords), np.inf)
        chosen = []
        for _ in range(limit):
            chosen.append(index)
            nearest = np.minimum(nearest, np.sum((coords - coords[index]) ** 2, axis=1))
            nearest[chosen] = -1
            index = int(nearest.argmax())
        selected[pair] = [points[i] for i in sorted(chosen)]

    rows = [row for row in project.read_bytes().splitlines() if not row.startswith(b'c ')]
    probe = project.with_name('overlap-probe-input.pto')
    probe.write_bytes(b'\n'.join(rows + control_rows(selected)) + b'\n')
    return probe


def _weak_pairs(native, project, count, refined, sizes, check):
    degrees = Counter(index for pair in refined for index in pair)
    weak = {pair for pair in combinations(range(count), 2)
            if min(degrees[index] for index in pair) < _MINIMUM_NEIGHBORS and pair not in refined}
    # Use preliminary geometry to find broad overlaps with little control-point support.
    if not refined:
        return weak, []
    probe = _rough_input(project, refined, sizes, check)
    for source_project in dict.fromkeys((probe, project)):
        try:
            targets = _overlap_samples(native, source_project, sizes, reduced=source_project != project)
            break
        except ValueError:
            check()
    else:
        return weak, []
    overlaps = {}
    for i in range(count):
        for k, j in enumerate(index for index in range(count) if index != i):
            w, h = sizes[j]
            xy = targets[i, k]
            inside = ((xy >= [0, 0]) & (xy < [w, h])).all(axis=1)
            overlaps[i, j] = int(inside.sum())
    rankings = sorted((min(overlaps[i, j], overlaps[j, i]), (i, j))
                      for i, j in combinations(range(count), 2) if len(refined.get((i, j), ())) < 8)
    selected = Counter()
    plausible = []
    for overlap, pair in reversed(rankings):
        if overlap < 5:
            break
        i, j = pair
        if min(selected[i], selected[j]) >= 2:
            continue
        selected.update(pair)
        plausible.append((overlap, pair))
    return weak, plausible


def _overlap_samples(native, project, sizes, *, reduced):
    count = len(sizes)
    rough = native.folder / 'rough.pto'
    native.run('rough', 'autooptimiser', '-a', '-o', rough, project)
    equi = native.modify('rough-equi', rough, '--projection=2', '--fov=360x180',
                         '--canvas=3600x1800', '--crop=0,3600,0,1800')
    source = np.array([(i, x * w, y * h) for i, (w, h) in enumerate(sizes)
                       for x in (.12, .3, .5, .7, .88) for y in (.12, .3, .5, .7, .88)])
    common = native.transform(equi, source).reshape(count, -1, 2)
    if reduced and (not np.isfinite(common).all() or np.any((common == -1).all(axis=(1, 2)))):
        raise ValueError('粗解投影未覆盖全部照片。')
    targets = np.array([(j, x, y) for i in range(count) for j in range(count) if i != j
                        for x, y in common[i]])
    return native.transform(equi, targets, inverse=True).reshape(count, count - 1, -1, 2)


def _supplement_originals(native, paths, plausible, controls, check, progress):
    pairs = [pair for overlap, pair in plausible if overlap >= 8 and len(controls.get(pair, ())) < 5]
    pairs = pairs[:_MAX_ORIGINAL_SUPPLEMENTS]
    for number, pair in enumerate(pairs, 1):
        check()
        progress(f'在原片上补搜弱连接 · {number}/{len(pairs)} 对')
        i, j = pair
        project = native.folder / f'supplement-{i}-{j}.pto'
        result = native.folder / f'supplement-{i}-{j}-matched.pto'
        try:
            native.run('supplement_init', 'pto_gen', '-o', project, paths[i], paths[j])
            native.run('supplement_original', 'cpfind', '--allpairs', '-p', native.folder, '-c',
                       '-o', result, project)
            found = control_groups(result.read_bytes().splitlines()).get((0, 1), ())
        except (ValueError, FileNotFoundError):
            check()
            continue
        if len(found) >= 5:
            controls[pair] = found


def prepare_matches(native, paths, project, progress, validate, check):
    """Build a connected PTO plus the original-photo evidence used for camera fitting."""
    initial = project.read_bytes()
    rows = initial.splitlines()
    originals = _Originals(paths)
    features = _proxy_features(originals, check, progress)
    pairs = list(combinations(range(len(paths)), 2))
    groups = _candidate_groups(features, pairs, check, progress)
    controls = control_groups(_refine(groups, originals, check, progress))
    project.write_bytes(b'\n'.join(rows + control_rows(controls)) + b'\n')
    stop_masks = Event()

    def check_masks():
        check()
        if stop_masks.is_set():
            raise InterruptedError('同名点准备已结束')

    with ThreadPoolExecutor(max_workers=1) as pool:
        geometry_job = pool.submit(load_control_geometry, rows, paths, check_masks, lambda message: None)
        try:
            return _finish_matches(native, paths, project, progress, validate, check, initial, rows,
                                   originals, features, pairs, controls, geometry_job)
        finally:
            stop_masks.set()


def _finish_matches(native, paths, project, progress, validate, check, initial, rows,
                    originals, features, pairs, controls, geometry_job):
    weak, plausible = _weak_pairs(native, project, len(paths), controls, image_sizes(rows), check)
    weak.update(pair for _, pair in plausible)
    weak.update(pair for pair in pairs if pair[1] - pair[0] <= 2 and pair not in controls)
    supplement = _candidate_groups(features, sorted(weak), check, progress, supplement=True)
    for pair, refined in control_groups(_refine(supplement, originals, check, progress)).items():
        if len(refined) > len(controls.get(pair, ())):
            controls[pair] = refined
    _supplement_originals(native, paths, plausible, controls, check, progress)
    raw = b'\n'.join(rows + control_rows(controls)) + b'\n'
    project.write_bytes(raw)
    try:
        validate(project, paths)
    except ValueError:
        check()
        project.write_bytes(initial)
        return None

    try:
        geometry = geometry_job.result()
        selected = geometry.select(controls, check)
        project.write_bytes(b'\n'.join(rows + control_rows(selected)) + b'\n')
        validate(project, paths)
    except (ValueError, np.linalg.LinAlgError, cv2.error):
        check()
        progress('使用原片精配结果清理同名点')
        project.write_bytes(raw)
        try:
            native.run('clean', 'cpclean', '-o', project, project)
            validate(project, paths)
        except ValueError:
            check()
            project.write_bytes(initial)
            return None
        geometry = None
    return PreparedControls(controls, geometry)


