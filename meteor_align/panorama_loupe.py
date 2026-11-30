"""Sample a small window of the adopted composition at native output resolution."""
from dataclasses import replace
import re

import numpy as np
import tifffile

from . import desktop_stitch as stitch, partitioned_panorama as partition
from .panorama_encoding import display_output_window


def render(folder, composition, size, paths, point, diameter, cancelled, budget):
    paths = tuple(path.resolve(strict=True) for path in paths)
    _, profile = stitch._input_details(paths)
    full = stitch._export_layout(composition, folder / 'full.pto', size)
    stitch._validate_alignment(full.pto, paths)
    owners, low = partition._seams(folder, composition, size, paths, profile, cancelled, budget)
    _, fw, fh, _ = stitch._parameters(full.pto)
    _, sw, sh, _ = stitch._parameters(low.pto)
    # point is a fraction of the displayed crop, not of the uncropped PTO chart.
    panorama_line, crop, _, _, _ = stitch._composition_parts(composition)
    _, pw, ph, _ = stitch._panorama_fields(panorama_line)
    cx = round((crop[0] + point[0]*(crop[1]-crop[0]) - pw/2)*fw/pw + fw/2)
    cy = round((crop[2] + point[1]*(crop[3]-crop[2]) - ph/2)*fw/pw + fh/2)
    x, y = cx - diameter//2, cy - diameter//2
    left, right, top, bottom = full.crop
    l, r = max(left, x-partition.HALO), min(right, x+diameter+partition.HALO)
    t, b = max(top, y-partition.HALO), min(bottom, y+diameter+partition.HALO)
    local = replace(full, pto=folder/'crop.pto', crop=(l,r,t,b))
    line = re.compile(rb'(?m)^p [^\r\n]+')
    local.pto.write_bytes(line.sub(lambda m: re.sub(rb' S[\d,]+', f' S{l},{r},{t},{b}'.encode(), m[0]),
                                    full.pto.read_bytes()))
    native = stitch._Native(folder, cancelled, budget)
    native.run('local', 'nona', '-r', 'ldr', '-p', 'UINT16', '-m', 'TIFF_m',
               '-z', 'NONE', '-o', 'layer-', local.pto)
    files = sorted(folder.glob('layer-*.tif'))
    if files:
        stitch._repair_stereo_axis(native, local, files)
    layers = [(0, 0, np.empty((0,0,4), np.uint16))] * len(paths)
    for path, (lx,ly,_,_) in zip(files, stitch._remap_geometry(files, profile)):
        stitch._check_cancelled(cancelled)
        layers[int(path.stem.split('-')[-1])] = lx, ly, tifffile.imread(path)
    xx = np.floor((np.arange(l,r)+.5-fw/2)*sw/fw+sw/2-low.crop[0]).astype(int)
    yy = np.floor((np.arange(t,b)+.5-fh/2)*sw/fw+sh/2-low.crop[2]).astype(int)
    selected = owners[np.ix_(yy.clip(0,owners.shape[0]-1),xx.clip(0,owners.shape[1]-1))]
    pixels = partition._window(layers, selected, l, t, (0,), cancelled)
    result = np.zeros((diameter,diameter,4), np.uint16)
    x0, x1 = max(x, l), min(x + diameter, r)
    y0, y1 = max(y, t), min(y + diameter, b)
    result[y0-y:y1-y, x0-x:x1-x] = pixels[y0-t:y1-t, x0-l:x1-l]
    return display_output_window(result, False, profile, dict(format='png',bits=8,color='srgb'))
