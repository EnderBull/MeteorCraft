"""First-time Dunhuang desktop alignment and color/geometry acceptance from originals.

Run with the project Python and PYTHONPATH set to the checkout. The desktop pipeline
uses .local/project-dependencies/hugin-2026/Hugin/bin and resources/models/skyseg.onnx.
The output directory must already exist. Rendering and backend caches use new temporary storage.
"""
import argparse
from collections import defaultdict
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import imagecodecs
import numpy as np
from PIL import Image, ImageCms, ImageDraw
import tifffile

from meteor_align.desktop_stitch import _Native, _validate_alignment, render_export, render_preview
from meteor_align.panorama_control_geometry import control_groups, image_sizes


TIMING_SCOPE = {
    'read_and_luminance_s': 'Union of wall-clock intervals spent reading/extracting matching luminance across workers.',
    'pair_matching_s': 'Matcher wall time less the reading union, including SIFT, overlap probe, refinement, '
                       'star matching and control selection.',
    'color_conversion_s': 'Embedded profile validation and actual display/output ICC transform calls.',
    'preview_wall_s': 'Complete first-call render_preview, including camera and photometric solving, '
                      'layout, Nona, Enblend and output encoding. Excludes verification hashes and subsequent export.',
    'cache': 'Fresh application cache. Before-run SHA-256 reads all source files and can warm the OS page cache.',
}


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            sha.update(block)
    return sha.hexdigest()


def profile_name(data):
    return ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(data))).strip()


def measure(errors):
    if not len(errors) or not np.isfinite(errors).all():
        raise ValueError('Control errors are empty or non-finite')
    median, p95 = np.percentile(errors, (50, 95))
    return dict(count=len(errors), median=float(median), p95=float(p95))


def comparison(previous, current):
    delta = {key: {metric: current[key][metric] - previous[key][metric]
                   for metric in ('median', 'p95')} for key in previous}
    return dict(previous=previous, current=current, current_minus_previous=delta)


def control_errors(native, equi, controls, rows):
    left, right, cross = [], [], []
    for (i, j), points in controls.items():
        for x, y, u, v in points:
            left.append([i, x, y])
            right.append([j, u, v])
            cross.append(rows[i] != rows[j])
    left, right = np.asarray(left), np.asarray(right)
    positions = native.transform(equi, np.vstack((left, right)))
    if not np.isfinite(positions).all() or (positions == -1).all(axis=1).any():
        raise ValueError('Unprojectable accepted control')
    a, b = np.split(positions, 2)
    targets = np.vstack((np.c_[right[:, 0], a], np.c_[left[:, 0], b]))
    xy = native.transform(equi, targets, inverse=True)
    if not np.isfinite(xy).all() or (xy == -1).all(axis=1).any():
        raise ValueError('Accepted control cannot be transferred into the opposite camera')
    # Average the forward and reverse errors, measured at original sensor resolution.
    errors = np.linalg.norm(xy - np.vstack((right[:, 1:], left[:, 1:])), axis=1)
    error = np.mean(np.split(errors, 2), axis=0)
    return dict(all_original_px=measure(error), cross_row_original_px=measure(error[cross]))


def holdout_errors(native, camera, paths, fixture):
    """Transfer independently measured stars/terrain into the second original photo."""
    indices = {p.stem: i for i, p in enumerate(paths)}
    observations = []
    for row in json.loads(fixture.read_text(encoding='utf8')):
        i, j = (indices[name] for name in row['pair'])
        for point in row['points']:
            observations.append(([i, *point['source']], [j, *point['target']],
                                 row['region'] + '_' + point.get('domain', 'ground')))
    start, end, labels = zip(*observations)
    end = np.asarray(end)
    forward = native.transform(camera, start)
    transferred = native.transform(camera, np.c_[end[:, 0], forward], inverse=True)
    if (forward == -1).all(axis=1).any() or (transferred == -1).all(axis=1).any():
        raise ValueError('Unprojectable independent observation')
    errors = np.linalg.norm(transferred - end[:, 1:], axis=1)
    return {label: measure(errors[np.asarray(labels) == label]) for label in sorted(set(labels))}


def verify_solved_stars(paths, rows, get_mask):
    """Independently remeasure both original-image endpoints of solved, low-SNR controls."""
    from scipy.spatial import cKDTree
    from meteor_align.panorama_faint_stars import detect_stars
    from meteor_align.tiff_luminance import LuminanceReader

    groups = control_groups(rows)
    reader = LuminanceReader(paths, max_bytes=0)
    seen = {}
    examined = set()
    controls = 0
    confirmed = []
    tolerance = .02  # Original pixels, per endpoint, including PTO serialization.
    # Begin at the upper and middle capture rows and their crossing overlaps.
    priority = (2, 15, 13, 14, 12, 24, 3, 7, 20, 9, 22, 16)
    for index in dict.fromkeys((*priority, *range(len(paths)))):
        stars = detect_stars(reader.get_full_raw(index), get_mask(index))
        seen[index] = (stars, cKDTree(stars.xy))
        for (i, j), points in groups.items():
            if i not in seen or j not in seen or (i, j) in examined:
                continue
            examined.add((i, j))
            controls += len(points)
            points = np.asarray(points)
            a, b = seen[i], seen[j]
            if not len(a[0].xy) or not len(b[0].xy):
                continue
            da, ia = a[1].query(points[:, :2])
            db, ib = b[1].query(points[:, 2:])
            valid = (da <= tolerance) & (db <= tolerance) & (a[0].low_snr[ia] | b[0].low_snr[ib])
            for k in np.flatnonzero(valid):
                confirmed.append(dict(frames=[paths[i].name, paths[j].name], pto_xy=points[k].tolist(),
                    centroid_error_px=[float(da[k]), float(db[k])],
                    low_snr_endpoint=[bool(a[0].low_snr[ia[k]]), bool(b[0].low_snr[ib[k]])]))
        if confirmed:
            break
    return dict(sampling='Target upper/middle-row overlaps, stop after the first frame yielding a confirmation.',
                sampled_frames=[paths[i].name for i in seen], sampled_edges=len(examined),
                sampled_solved_controls=controls, endpoint_tolerance_px=tolerance,
                low_snr='At least one SEP background-subtracted peak <= 10 times local RMS',
                confirmed_low_snr_controls=len(confirmed), controls=confirmed)


def geometry_report(paths, pto, reference, native, fixtures=()):
    _validate_alignment(pto, paths)
    data = pto.read_bytes().splitlines()
    groups = control_groups(data)
    graph = defaultdict(set)
    for i, j in groups:
        graph[i].add(j)
        graph[j].add(i)
    seen, pending = set(), [0]
    while pending:
        i = pending.pop()
        if i not in seen:
            seen.add(i)
            pending.extend(graph[i] - seen)
    def equi(name, camera):
        return native.modify(name, camera, '--projection=2', '--canvas=3600x1800',
                             '--fov=360x180', '--crop=0,3600,0,1800')

    current = equi('current-equi', pto)
    if reference:
        _validate_alignment(reference, paths)
        previous = equi('reference-equi', reference)
    # The shoot has rings at approximately 0, 30, 60 and 90 degrees elevation.
    # Classify optical axes once in the independent solution when supplied.
    size = image_sizes(data)
    centers = np.c_[np.arange(len(paths)), (size - 1) / 2]
    y = native.transform(previous if reference else current, centers)[:, 1]
    rows = np.rint((90 - (y + .5) / 10) / 30).astype(int)
    report = dict(connected_frames=len(seen), total_frames=len(paths), edges=len(groups),
                  control_points=sum(map(len, groups.values())),
                  ordinary_control_residual=control_errors(native, current, groups, rows))
    if reference:
        fixed = control_groups(reference.read_bytes().splitlines())
        report['previous_production_controls'] = dict(reference=str(reference), sha256=digest(reference),
            **comparison(control_errors(native, previous, fixed, rows),
                         control_errors(native, current, fixed, rows)))
    for fixture in fixtures:
        by_fixture = report.setdefault('independent_original_px', {})
        observed = holdout_errors(native, current, paths, fixture)
        evidence = dict(sha256=digest(fixture), current=observed)
        if reference:
            evidence.update(comparison(holdout_errors(native, previous, paths, fixture), observed))
        by_fixture[fixture.name] = evidence
    return report


def rgba_digest(path):
    with tifffile.TiffFile(path) as image:
        return hashlib.sha256(image.pages[0].asarray().tobytes()).hexdigest()


def color_report(result, export, source_icc, proof, previous_display, export_blend_digest):
    with tifffile.TiffFile(result['tiff']) as tiff:
        page = tiff.pages[0]
        rgba = page.asarray()
        preview_profile_equal = page.tags[34675].value == source_icc
        preview_straight = page.extrasamples == (tifffile.EXTRASAMPLE.UNASSALPHA,)
    with tifffile.TiffFile(export) as tiff:
        page = tiff.pages[0]
        export_profile_equal = page.tags[34675].value == source_icc
        export_straight = page.extrasamples == (tifffile.EXTRASAMPLE.UNASSALPHA,)
        export_bits = page.bitspersample
        export_size = [page.imagewidth, page.imagelength]
        export_alpha = page.asarray()[..., 3]
    with Image.open(result['image']) as image:
        display_profile = image.info['icc_profile']
        actual = np.array(image.convert('RGBA'))
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    # The ICC header creation timestamp occupies bytes 24..35.
    canonical_srgb = display_profile[:24] + display_profile[36:] == srgb[:24] + srgb[36:]
    # Reconstruct the complete display independently from the actual TIFF pixels,
    # including uncovered pixels. Use 16-bit LittleCMS before rounding to 8-bit.
    converted = imagecodecs.cms_transform(
        np.ascontiguousarray(rgba[..., :3]), source_icc, srgb,
        colorspace='RGB', outcolorspace='RGB', outdtype='uint16',
        intent=imagecodecs.CMS.INTENT.RELATIVE_COLORIMETRIC)
    expected = np.concatenate((converted, rgba[..., 3:]), axis=2)
    expected = ((expected.astype(np.uint32) + 128) // 257).astype(np.uint8)
    difference = np.abs(actual.astype(np.int16) - expected)
    images = [('Desktop sRGB preview', Image.fromarray(actual)),
              ('16-bit ICC reference', Image.fromarray(expected))]
    if previous_display:
        with Image.open(previous_display) as old:
            images.insert(0, ('Previous desktop preview', old.convert('RGBA')))
    board = Image.new('RGB', (360 * len(images), 388), (35, 35, 35))
    draw = ImageDraw.Draw(board)
    for i, (label, panel) in enumerate(images):
        panel.thumbnail((360, 360), Image.Resampling.LANCZOS)
        board.paste(panel, (360*i, 0), panel)
        draw.text((360*i+8, 368), label, fill='white')
    board.save(proof, quality=87, icc_profile=display_profile)
    return dict(source_profile=profile_name(source_icc), profile_sha256=hashlib.sha256(source_icc).hexdigest(),
                preview_tiff_icc_byte_equal=preview_profile_equal, export_tiff_icc_byte_equal=export_profile_equal,
                preview_tiff_straight_alpha=preview_straight, export_tiff_straight_alpha=export_straight,
                preview_tiff_bits=int(rgba.itemsize*8), export_tiff_bits=int(export_bits),
                display_profile=profile_name(display_profile), canonical_srgb_except_timestamp=canonical_srgb,
                display_size=list(actual.shape[1::-1]),
                export_size=export_size, export_blend_rgba16_sha256=export_blend_digest,
                export_rgba16_equals_blend=rgba_digest(export) == export_blend_digest,
                export_has_covered_and_transparent_pixels=bool(
                    np.any(export_alpha == 0) and np.any(export_alpha == 65535)),
                reference_compared_pixels=actual.shape[0]*actual.shape[1],
                srgb_max_error_8bit=int(difference[..., :3].max()),
                alpha_max_error_8bit=int(difference[..., 3].max()))


def run(args):
    source = args.source.resolve(strict=True)
    out = args.output.resolve(strict=True)
    if out.is_relative_to(source) or not out.is_dir():
        raise ValueError('Select an existing output directory outside the original photos')
    paths = sorted(p for p in source.iterdir() if p.suffix.lower() in ('.tiff', '.tif'))
    if len(paths) != 42:
        raise ValueError(f'Expected 42 original TIFFs, found {len(paths)}')
    inventory = lambda: {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in source.iterdir()}
    initial = inventory()
    print('Hashing all 42 originals before the run', flush=True)
    before = {p.name: digest(p) for p in paths}
    profiles = set()
    for p in paths:
        with tifffile.TiffFile(p) as tiff:
            page = tiff.pages[0]
            if page.shape != (4000, 6000, 3) or page.dtype != np.uint16:
                raise ValueError(f'Unexpected source dimensions or depth in {p.name}')
            profiles.add(page.tags[34675].value)
    source_icc, = profiles
    timings = {}
    report = dict(accepted=False, dataset=str(source), source_sha256=before,
                  source_bytes=sum(p.stat().st_size for p in paths),
                  fresh_application_cache=True, os_disk_cache_controlled=False, timing_scope=TIMING_SCOPE)
    try:
        with TemporaryDirectory(prefix='direct-tiff-', dir=out) as scratch:
            root = Path(scratch)
            os.environ.update(METEOR_CACHE_ROOT=str(root/'cache'), METEOR_CONFIG_HOME=str(root/'settings'),
                              TEMP=scratch, TMP=scratch, TMPDIR=scratch)
            preview = root/'preview'
            preview.mkdir()
            # Capture Python TIFF creates even if the file is immediately removed.
            # Native tools' persistent matching artifacts are inventoried at every
            # progress boundary, including the transition to remapping.
            written = set()
            pre_render = True
            def audit(event, args):
                if event == 'open' and isinstance(args[0], str):
                    name, _, flags = args
                    if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT) and name.lower().endswith(('.tif', '.tiff')):
                        path = Path(name).resolve()
                        if path.is_relative_to(source):
                            raise RuntimeError(f'Attempt to write original {path}')
                        if pre_render:
                            written.add(str(path))
            sys.addaudithook(audit)
            def progress(msg):
                nonlocal pre_render
                if pre_render:
                    written.update(str(p) for p in root.rglob('*') if p.suffix.lower() in ('.tif', '.tiff'))
                if '测量原片覆盖' in msg:
                    pre_render = False
                print(msg, flush=True)
            start = perf_counter()
            result = render_preview(paths, 'surround', None, preview, progress, lambda: False, timings=timings)
            report['timings_seconds'] = {
                '读图与亮度提取': timings['read_and_luminance_s'], '色彩转换': timings['color_conversion_s'],
                '图对匹配': timings['pair_matching_s'], '总预览耗时': perf_counter()-start}
            report['used_proxy_matches'] = result['used_proxy_matches']
            report['pre_render_working_copies'] = sorted(written)
            report['pre_render_working_copy_count'] = len(written)
            report['matcher'] = timings
            _validate_alignment(result['alignment'], paths)
            native = _Native(root, lambda: False)
            report['geometry'] = geometry_report(paths, result['alignment'], args.reference_pto, native,
                                                 args.independent_points)
            export_work = root/'export'
            export_work.mkdir()
            start = perf_counter()
            export_timings = {}
            export_blend_digest = None
            def export_progress(message):
                nonlocal export_blend_digest
                if '编码全景成片' in message:
                    blend, = export_work.glob('export-*/panorama.tif')
                    export_blend_digest = rgba_digest(blend)
                progress(message)

            export = render_export(paths, result['composition'], result['native_size'],
                                   dict(width=800, bits=16, color='source', format='tiff'), export_work,
                                   root/'export.tif', export_progress, lambda: False, timings=export_timings)
            report['export_wall_s'] = perf_counter()-start
            report['export_color_conversion_s'] = export_timings['color_conversion_s']
            color = report['color'] = color_report(result, export, source_icc, out/'preview-comparison.jpg',
                                                    args.reference_display, export_blend_digest)
            from meteor_align.sky_segment import segment_probability
            sampled = report['sampled_solved_stars'] = verify_solved_stars(
                paths, result['alignment'].read_bytes().splitlines(), lambda i: segment_probability(paths[i]))
            report['checks'] = dict(
                original_path_project=result['used_proxy_matches'] and not written,
                connected=report['geometry']['connected_frames'] == len(paths),
                retained_low_snr_stars=sampled['confirmed_low_snr_controls'] > 0,
                full_resolution_stars=timings.get('faint_star_detections', 0) > 0 and
                                      timings.get('faint_star_matches', 0) > 0 and
                                      timings.get('faint_star_controls_in_solved_pto', 0) > 0 and
                                      timings.get('faint_star_low_snr_matches', 0) > 0,
                icc=color['source_profile'] == 'Adobe RGB (1998)' and
                    color['preview_tiff_icc_byte_equal'] and color['export_tiff_icc_byte_equal'],
                color_depth=color['preview_tiff_bits'] == color['export_tiff_bits'] == 16,
                lossless_export=color['export_rgba16_equals_blend'],
                alpha=color['preview_tiff_straight_alpha'] and color['export_tiff_straight_alpha'] and
                      color['export_has_covered_and_transparent_pixels'] and color['alpha_max_error_8bit'] == 0,
                srgb=color['canonical_srgb_except_timestamp'] and color['srgb_max_error_8bit'] == 0,
                stage_seconds=all(v > 0 for v in report['timings_seconds'].values()))
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        print('Rechecking all 42 source SHA-256 digests', flush=True)
        after = {p.name: digest(p) for p in paths}
        report['source_hashes_unchanged'] = before == after
        report['source_inventory_unchanged'] = initial == inventory()
        report['accepted'] = bool('checks' in report and all(report['checks'].values()) and
                                  report['source_hashes_unchanged'] and report['source_inventory_unchanged'])
        (out/'dunhuang-acceptance.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    if not report['accepted']:
        raise ValueError(f'Acceptance checks failed: {report["checks"]}')
    print(report['timings_seconds'], report['geometry']['ordinary_control_residual'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-pto', type=Path)
    parser.add_argument('--reference-display', type=Path)
    parser.add_argument('--independent-points', type=Path, nargs='*', default=[])
    run(parser.parse_args())
