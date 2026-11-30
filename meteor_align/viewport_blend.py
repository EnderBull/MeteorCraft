"""Blend a non-wrapping display window with six bands on its original grid."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from meteor_align.desktop_stitch import _check_cancelled
from meteor_align.partitioned_panorama import HALO
from meteor_align.performance import workers


def _feed_area(mask):
    x, y, w, h = cv2.boundingRect(mask)
    # Keep the pyramid phase and enough pixels for both Gaussian pyramids.
    step = 64
    return (max(0, (x-HALO)//step*step), max(0, (y-HALO)//step*step),
            min(mask.shape[1], (x+w+HALO+step-1)//step*step),
            min(mask.shape[0], (y+h+HALO+step-1)//step*step))


def _colors(piece, area, shape):
    sx, sy, pixels, valid = piece
    l, t, r, b = area
    h, w = valid.shape
    if sx <= l and sy <= t and sx+w >= r and sy+h >= b and valid[t-sy:b-sy, l-sx:r-sx].all():
        return (pixels[t-sy:b-sy, l-sx:r-sx, :3] >> 1).astype(np.int16)
    available = np.zeros(shape, bool)
    available[sy:sy+h, sx:sx+w] = valid
    colors = np.empty((b-t, r-l, 3), np.int16)
    left, top, right, bottom = max(l, sx), max(t, sy), min(r, sx+w), min(b, sy+h)
    if left < right and top < bottom:
        colors[top-t:bottom-t, left-l:right-l] = pixels[top-sy:bottom-sy, left-sx:right-sx, :3] >> 1
    missing = ~available[t:b, l:r]
    if missing.any():
        # Use whole-window labels so ties at source edges resolve exactly as
        # they do in the formal blender. Only gather colors needed for this feed.
        _, labels = cv2.distanceTransformWithLabels(np.uint8(~available), cv2.DIST_L2, 5,
                                                     labelType=cv2.DIST_LABEL_PIXEL)
        positions = np.flatnonzero(valid)[labels[t:b, l:r][missing]-1]
        yy, xx = np.divmod(positions, w)
        colors[missing] = pixels[yy, xx, :3] >> 1
    return colors


def blend_window(layers, owners, x, y, cancelled):
    height, width = owners.shape
    result = np.zeros((height, width, 4), np.uint16)
    fallback = np.full(owners.shape, -1, np.int32)
    available_owner = np.zeros(owners.shape, bool)
    pieces = {}
    for index, (sx, sy, layer) in enumerate(layers):
        _check_cancelled(cancelled)
        l, t = max(x, sx), max(y, sy)
        r, b = min(x+width, sx+layer.shape[1]), min(y+height, sy+layer.shape[0])
        if l >= r or t >= b:
            continue
        pixels = layer[t-sy:b-sy, l-sx:r-sx]
        valid = pixels[..., 3] > 0
        if not valid.any():
            continue
        roi = np.s_[t-y:b-y, l-x:r-x]
        alpha = result[..., 3][roi]
        np.maximum(alpha, pixels[..., 3], out=alpha)
        available_owner[roi] |= valid & (owners[roi] == index)
        fallback[roi][valid] = index
        pieces[index] = l-x, t-y, pixels, valid
    if not pieces:
        return result
    selected = np.where(available_owner, owners, fallback)
    blender = cv2.detail_MultiBandBlender(0, 6)
    blender.prepare((0, 0, width, height))
    def prepare(index):
        _check_cancelled(cancelled)
        mask = np.uint8(selected == index) * 255
        area = _feed_area(mask)
        l, t, r, b = area
        return _colors(pieces[index], area, owners.shape), mask[t:b, l:r].copy(), (l, t)

    # Prepare independent color buffers concurrently; feed the pyramid in its
    # original order. The queue also bounds the number of live color buffers.
    indices = iter(int(i) for i in np.unique(selected) if i >= 0)
    count = workers(max(width*height*48, 96*1024**2), limit=3)
    with ThreadPoolExecutor(max_workers=count) as pool:
        pending = deque()
        for index in indices:
            pending.append(pool.submit(prepare, index))
            if len(pending) == count:
                blender.feed(*pending.popleft().result())
        for future in pending:
            blender.feed(*future.result())
    colors, _ = blender.blend(None, None)
    result[..., :3] = colors.clip(0, 32767).astype(np.uint16)*2
    result[result[..., 3] == 0] = 0
    return result
