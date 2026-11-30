"""Measure existing mappings against independently extracted source centroids.

No transform is fitted. Mutual matching uses an 8 source-pixel gate; unmatched
predictions are reported separately. This is not blind catalogue validation.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def inspect(project_path, pairs):
    from meteor_align.project import load_project
    from meteor_align.astrometry import bound_model
    from meteor_align.core import star_points
    from meteor_align.image_input import read_image
    from meteor_align.sky_region import rendering_region, region_contains

    sources = {s['id']: s for s in load_project(project_path)['sources']}
    loaded = {}
    def source(key):
        if key not in loaded:
            row = sources[key]
            model = bound_model(row['astrometry'], row['path'])
            mask = rendering_region(row)
            points = star_points(read_image(row['path']), mask).reshape(-1, 2)
            loaded[key] = model, mask, points
        return loaded[key]
    results = []
    for first, second in pairs:
        a, _, pa = source(first)
        b, mask, pb = source(second)
        if not len(pa) or not len(pb):
            results.append(dict(source=first, target=second, status='unmeasured',
                                reason='No centroids in one or both sources',
                                detected_source=len(pa), detected_target=len(pb)))
            continue
        predicted = b.sky_to_pixel_points(a.pixel_to_sky_points(pa))
        w, h = b.image_width_px, b.image_height_px
        valid = region_contains(predicted, (w, h), mask)
        valid &= np.isfinite(predicted).all(axis=1)
        valid &= (predicted[:, 0] >= 10) & (predicted[:, 0] < w-10)
        valid &= (predicted[:, 1] >= 10) & (predicted[:, 1] < h-10)
        predicted = predicted[valid]
        row = dict(source=first, target=second, detected_source=len(pa), detected_target=len(pb),
                   predicted_inside=len(predicted), paired=0, unmatched=len(predicted))
        if len(predicted) and len(pb):
            distance, closest = cKDTree(pb).query(predicted)
            _, reverse = cKDTree(predicted).query(pb)
            selected = (reverse[closest] == np.arange(len(predicted))) & (distance < 8)
            error = distance[selected]
            row.update(paired=len(error), unmatched=int((~selected).sum()))
            if len(error):
                row.update(median_px=float(np.median(error)), p95_px=float(np.percentile(error, 95)),
                           max_px=float(error.max()), over_3px=int((error > 3).sum()))
        results.append(row)
    return dict(scope=__doc__, pairs=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--pair', nargs=2, action='append', required=True)
    args = parser.parse_args()
    result = inspect(args.project, args.pair)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(result['pairs'], ensure_ascii=False))
