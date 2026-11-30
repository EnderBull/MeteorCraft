"""Compare preview alpha, fixed ownership and real source geometry near its edges.

This checks geometric support and photographic masks, not texture quality.
Original TIFFs are only opened for their dimensions; no fitting is performed.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import tifffile


def sample(array, points):
    q = np.nan_to_num(points, nan=-100000., posinf=-100000., neginf=-100000.).astype(np.float32)
    return cv2.remap(array, q[:, 0, None], q[:, 1, None], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)[:, 0]


def inspect(evidence):
    from meteor_align.local_projection import load_recipe
    from meteor_align.panorama_target import canvas_from_payload
    from meteor_align.catalog_solver import vectors
    from meteor_align.astrometry import bound_model
    from meteor_align.ground_camera import pixels
    from meteor_align.local_matte import sky_matte, terrain_envelope

    observed = json.loads(evidence.read_text(encoding='utf-8-sig'))['result']
    recipe, project, report = load_recipe(observed['recipe'])
    canvas = canvas_from_payload(observed['coverage']['canvas'])
    fixed, ground = report['fixed_scene'], report['ground']
    fixed_canvas = canvas_from_payload(fixed['canvas'])
    with np.load(fixed['path']) as archive:
        fixed_alpha = archive['alpha']
    with Image.open(observed['image']) as image:
        alpha = np.asarray(image.convert('RGBA'))[:, :, 3]
    h, w = alpha.shape
    if list(canvas.size) != [w, h]:
        raise ValueError('Preview image dimensions differ from its recorded canvas')
    grid = np.arange(12, 988, 16) / 1000
    xy = {
        'left': [[x*w, y*h] for x in (.032, .040, .048) for y in grid],
        'right': [[x*w, y*h] for x in (.951, .959, .967) for y in grid],
        'top': [[x*w, y*h] for y in (.032, .040, .048) for x in grid],
        'bottom': [[x*w, y*h] for y in (.951, .959, .967) for x in grid],
    }
    coordinates = np.rint(np.concatenate([np.asarray(points) for points in xy.values()]))
    sky = canvas.pixel_to_sky_points(coordinates)
    rays = vectors(sky)
    owned = sample(fixed_alpha, fixed_canvas.sky_to_pixel_points(sky)) > 1e-5
    ground_support = np.zeros(len(coordinates), bool)
    sky_support = np.zeros(len(coordinates), bool)
    for item in project['sources']:
        with tifffile.TiffFile(item['path']) as image:
            sh, sw = image.pages[0].shape[:2]
        prob = np.load(Path(recipe['probability_folder']) / (item['id'] + '-prob.npy'))
        for kind in ('sky', 'ground'):
            if kind == 'sky':
                if item['content_role'] == 'ground':
                    continue
                q = bound_model(item['astrometry'], item['path']).sky_to_pixel_points(sky)
                mask = sky_matte(prob, item)
            else:
                if item['id'] not in ground['poses']:
                    continue
                q = pixels(rays @ np.asarray(ground['poses'][item['id']]).T, ground, item['id'])
                mask = terrain_envelope(prob, item['content_role'], wide=True)
            valid = np.isfinite(q).all(axis=1)
            valid &= (q[:, 0] > 1) & (q[:, 0] < sw-2) & (q[:, 1] > 1) & (q[:, 1] < sh-2)
            values = sample(mask, (q + .5) * np.array(mask.shape[::-1]) / [sw, sh] - .5)
            if kind == 'sky':
                sky_support |= valid & (values < .001)
            else:
                ground_support |= valid & (values > .9)
    actual = alpha[np.rint(coordinates[:, 1]).astype(int), np.rint(coordinates[:, 0]).astype(int)] > 0
    rows = {}
    offset = 0
    for key, points in xy.items():
        selected = slice(offset, offset + len(points))
        rows[key] = dict(samples=len(points), preview_alpha=int(actual[selected].sum()),
                         fixed_alpha=int(owned[selected].sum()), sky_support=int(sky_support[selected].sum()),
                         ground_support=int(ground_support[selected].sum()),
                         supported_ground_without_alpha=int((ground_support[selected] & ~actual[selected]).sum()))
        offset += len(points)
    return dict(scope=__doc__, evidence=str(evidence), fixed_canvas=fixed['canvas'], edges=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = inspect(args.evidence)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(result['edges'], ensure_ascii=False))
