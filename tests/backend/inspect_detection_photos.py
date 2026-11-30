"""Read-only real-photo detector evidence; outputs must be outside source folders."""
import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image, ImageCms


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', type=Path, required=True)
    parser.add_argument('--model-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', type=Path, action='append', default=[],
                        help='Prior results.json; draw the primary overlapping trail on one shared crop.')
    parser.add_argument('--regions', type=Path,
                        help='JSON records with path, roi [left,top,right,bottom], and observed points; for visual checks only.')
    parser.add_argument('photos', type=Path, nargs='+')
    args = parser.parse_args()
    output = args.output.resolve()
    for photo in args.photos:
        if output == photo.resolve().parent or photo.resolve().parent in output.parents:
            parser.error('Evidence must not be written inside a source folder.')
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.backend.resolve()))
    from meteor_align import meteor_detect, sky_segment
    from meteor_align.detail_cache import read_pixels
    from meteor_align.display_color import display_pixels, tiff_is_linear_srgb
    sky_segment.MODEL = args.model_root / 'resources/models/skyseg.onnx'
    if not sky_segment.MODEL.is_file():
        raise ValueError('Use the installed sky mask model for production-equivalent evidence.')
    records = []
    references = {row['path']: row for file in args.reference
                  for row in json.loads(file.read_text(encoding='utf-8'))}
    regions = [] if args.regions is None else json.loads(args.regions.read_text(encoding='utf-8'))
    for number, photo in enumerate(args.photos):
        before = sha256(photo)
        start = time.perf_counter()
        result = meteor_detect.detect(photo)
        elapsed = time.perf_counter() - start
        pixels = read_pixels(photo)
        linear = tiff_is_linear_srgb(photo)
        with tifffile.TiffFile(photo) as image:
            tag = image.pages[0].tags.get(34675)
            transform = None if tag is None else ImageCms.buildTransformFromOpenProfiles(
                ImageCms.ImageCmsProfile(io.BytesIO(tag.value)), ImageCms.createProfile('sRGB'), 'RGB', 'RGB')

        def display(array):
            encoded = display_pixels(array, linear)
            return encoded if transform is None else np.asarray(
                ImageCms.applyTransform(Image.fromarray(encoded), transform)).copy()

        height, width = pixels.shape[:2]
        scale = min(1., 1600 / max(width, height))
        overview = display(cv2.resize(pixels[:, :, :3], None, fx=scale, fy=scale,
                                      interpolation=cv2.INTER_AREA))
        for index, candidate in enumerate(result['candidates']):
            polygon = np.asarray(candidate['polygon'])
            outline = np.rint(polygon * scale).astype(np.int32)
            cv2.polylines(overview, [outline], True, (255, 180, 60), 1)
            cv2.putText(overview, str(index + 1), tuple(outline[0]), cv2.FONT_HERSHEY_SIMPLEX,
                        .6, (255, 180, 60), 1, cv2.LINE_AA)
            if index < 10:
                left, top = np.maximum(0, np.floor(polygon.min(0) - 50)).astype(int)
                right, bottom = np.minimum([width, height], np.ceil(polygon.max(0) + 51)).astype(int)
                crop = pixels[top:bottom, left:right, :3]
                ratio = min(1., 1800 / max(crop.shape[:2]))
                crop = cv2.resize(crop, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
                crop = display(crop)
                cv2.imencode('.jpg', cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
                             [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tofile(str(output / f'{number:02d}-{photo.stem}-c{index+1}.jpg'))
        cv2.imencode('.jpg', cv2.cvtColor(overview, cv2.COLOR_RGB2BGR),
                     [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tofile(str(output / f'{number:02d}-{photo.stem}.jpg'))
        prior = references.get(str(photo))
        comparison = None
        if prior is not None:
            if prior['sha256'] != before or prior['result']['size'] != result['size']:
                raise ValueError('Comparison source identity differs.')
            if prior['result']['candidates'] and result['candidates']:
                old = prior['result']['candidates'][0]
                old_points = np.asarray(old['polygon'])
                new = min(result['candidates'], key=lambda c: np.linalg.norm(
                    np.asarray(c['polygon']).mean(0) - old_points.mean(0)))
                new_points = np.asarray(new['polygon'])
                # An explicit proximity gate avoids presenting a different distant
                # candidate as the primary trail after the original was rejected.
                gate = max(300., .6 * float(np.linalg.norm(np.ptp(old_points, axis=0))))
                if np.linalg.norm(new_points.mean(0) - old_points.mean(0)) < gate:
                    points = np.concatenate((old_points, new_points))
                    left, top = np.maximum(0, np.floor(points.min(0) - 150)).astype(int)
                    right, bottom = np.minimum([width, height], np.ceil(points.max(0) + 151)).astype(int)
                    crop = pixels[top:bottom, left:right, :3]
                    ratio = min(1., 1600 / max(crop.shape[:2]))
                    shared = display(cv2.resize(crop, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA))
                    panels = []
                    for label, polygon, color in [('BEFORE', old_points, (100, 210, 255)),
                                                   ('AFTER', new_points, (255, 180, 60))]:
                        panel = shared.copy()
                        outline = np.rint((polygon - [left, top]) * ratio).astype(np.int32)
                        cv2.polylines(panel, [outline], True, color, 1)
                        cv2.putText(panel, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 1)
                        panels.append(panel)
                    cv2.imencode('.png', cv2.cvtColor(np.concatenate(panels, axis=1), cv2.COLOR_RGB2BGR))[1].tofile(
                        str(output / f'{number:02d}-{photo.stem}-comparison.png'))
                    comparison = dict(old_id=old['id'], new_id=new['id'], source_crop=list(map(int, [left, top, right, bottom])),
                                      note='Nearest primary trail, proximity gated; correspondence must be reviewed.')
        region_checks = []
        for region_index, region in enumerate(regions):
            if region['path'] != str(photo):
                continue
            left, top, right, bottom = map(int, region['roi'])
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                raise ValueError('Observed ROI lies outside source.')
            crop = display(pixels[top:bottom, left:right, :3])
            points = np.asarray(region.get('points', []), dtype=np.float32).reshape(-1, 2)
            coverage = []
            for candidate in result['candidates']:
                polygon = np.asarray(candidate['polygon'], dtype=np.float32)
                covered = [cv2.pointPolygonTest(polygon, tuple(map(float, point)), False) >= 0 for point in points]
                coverage.append(dict(id=candidate['id'], covered_points=covered))
                outline = np.rint(polygon - [left, top]).astype(np.int32)
                cv2.polylines(crop, [outline], True, (255, 180, 60), 1)
            for point in points:
                cv2.circle(crop, tuple(np.rint(point - [left, top]).astype(int)), 3, (100, 210, 255), 1)
            cv2.imencode('.png', cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))[1].tofile(
                str(output / f'{number:02d}-{photo.stem}-roi{region_index}.png'))
            region_checks.append(dict(roi=region['roi'], points=points.tolist(), candidates=coverage,
                                      same_candidate_covers_points=(any(all(c['covered_points']) for c in coverage)
                                                                    if len(points) else None),
                                      note='Observed image anchors only; not physical endpoints or semantic labels.'))
        after = sha256(photo)
        if before != after:
            raise ValueError(f'Source changed: {photo}')
        records.append(dict(path=str(photo), sha256=before, seconds=elapsed,
                            sky_model_sha256=sky_segment.SHA256,
                            comparison=comparison,
                            region_checks=region_checks,
                            timing_note='Sequential run; OS and analysis caches may be warm. Not a cold benchmark.',
                            result=result))
        (output / 'results.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
        print(photo.name, len(result['candidates']), round(elapsed, 3), flush=True)


if __name__ == '__main__':
    main()
