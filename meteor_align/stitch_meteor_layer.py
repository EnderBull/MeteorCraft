"""Small, source-bound meteor layers for the adopted desktop stitch."""
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import tifffile

from .display_color import display_pixels, is_linear_srgb, tiff_color_options
from .image_input import normalize
from .meteor_background import linear_to_srgb, srgb_to_linear
from .panorama_encoding import _convert_rgb, _profile
from .project import binding, signature
from . import target_sky
from .stitch_meteor import base_identity, check, current_alignment, forward, geometry
from .stitch_stars import camera_rays


def _linear(rgb, adobe):
    values = rgb.astype(np.float32) / 65535
    return values ** (563 / 256) if adobe else srgb_to_linear(values)


def _encoded(rgb, adobe):
    values = np.clip(rgb, 0, 1)
    values = values ** (256 / 563) if adobe else linear_to_srgb(values)
    return np.rint(values * 65535).astype(np.uint16)


def _sky_signal(pixels, polygon, adobe):
    """Estimate the local sky in linear RGB from a band outside the reviewed outline."""
    mask = np.zeros(pixels.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.rint(polygon * 256).astype(np.int32)], 1, shift=8)
    radius = 12
    ring = (cv2.dilate(mask, np.ones((2*radius+1, 2*radius+1), np.uint8)) >
            cv2.dilate(mask, np.ones((7, 7), np.uint8)))
    y, x = np.nonzero(ring)
    if len(x) < 40:
        raise ValueError("选区外缺少可测量的天空，请调整边界。")
    rgb = _linear(pixels, adobe)
    step = max(1, len(x) // 6000)
    x, y = x[::step], y[::step]
    samples = rgb[y, x]
    design = np.column_stack((np.ones(len(x)), x, y))
    good = np.ones(len(x), bool)
    for _ in range(3):
        plane = np.linalg.lstsq(design[good], samples[good], rcond=None)[0]
        residual = samples - design @ plane
        noise = np.maximum(1e-6, 1.4826*np.median(np.abs(residual[good]), axis=0))
        good = (np.abs(residual) < 3*noise).all(axis=1)
        if good.sum() < 20:
            raise ValueError("选区周围的天空估计不稳定，请调整边界。")
    yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
    sky = plane[0] + xx[..., None]*plane[1] + yy[..., None]*plane[2]
    signal = np.maximum(rgb - sky - noise, 0).astype(np.float32)
    return signal, mask


def _inverse(target, model, anchor, transform):
    """Invert the persisted forward model locally, verifying its pixel residual."""
    source = anchor + (target - forward(anchor[None], model)) @ transform.T
    for _ in range(5):
        estimate = forward(source, model)
        delta = target - estimate
        if np.max(np.linalg.norm(delta, axis=1)) < .01:
            break
        a = forward(source+[1, 0], model) - estimate
        b = forward(source+[0, 1], model) - estimate
        det = a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]
        if not np.isfinite(det).all() or np.any(np.abs(det) < 1e-10):
            raise ValueError("选区经过投影奇点，请缩小选区。")
        source += np.column_stack(((delta[:, 0]*b[:, 1]-delta[:, 1]*b[:, 0])/det,
                                   (a[:, 0]*delta[:, 1]-a[:, 1]*delta[:, 0])/det))
    return source


def _contains_projection_pole(edges, model):
    """Test singular directions inside the outline in the meteor camera's angular plane."""
    chart = model["chart"]
    kind = chart["kind"]
    if kind == 0:
        return False  # The rectilinear horizon already makes boundary samples non-finite.
    if kind == 4:
        poles = [[0, 0, -1]]
    elif kind == 6:
        poles = [[1, 0, 0], [-1, 0, 0]]
    else:
        poles = [[0, 1, 0], [0, -1, 0]]
    camera = model["camera"]
    rays = camera_rays(edges, np.asarray(camera["size"]), camera["kind"], camera["focal"],
                       np.asarray(camera["params"]))
    directions = np.asarray(poles) @ chart.get("pose", np.eye(3)) @ np.asarray(camera["orientation"]).T

    def angular_xy(vectors):
        radius = np.linalg.norm(vectors[:, :2], axis=1)
        angle = np.arctan2(radius, vectors[:, 2])
        return vectors[:, :2] * (angle / np.maximum(radius, 1e-15))[:, None]

    contour = angular_xy(rays).astype(np.float32)
    for ray, point in zip(directions, angular_xy(directions)):
        if ray[2] < 0 and np.linalg.norm(ray[:2]) < 1e-15:
            continue  # The backward optical axis is outside every supported camera image.
        if cv2.pointPolygonTest(contour, tuple(point), False) >= 0:
            return True
    return False


def projected_region(polygon, model, size):
    """Return the output pixel bounds and whether the projected outline was clipped."""
    polygon = np.asarray(polygon, dtype=float)
    if not np.isfinite(polygon).all():
        raise ValueError("原片选区坐标无效，请检查选区。")
    # Include curved edge extrema, even when the polygon has only four vertices.
    edges = np.concatenate([np.linspace(a,b,max(2,int(np.linalg.norm(a-b)/4)+2))
                            for a,b in zip(polygon,np.roll(polygon,-1,axis=0))])
    boundary = forward(edges, model)
    if not np.isfinite(boundary).all():
        raise ValueError("选区经过投影奇点，请检查选区和星点定位。")
    limit = np.asarray(size) - .5
    clipped = bool(np.any(boundary < -.5) or np.any(boundary > limit))
    if clipped:
        if np.linalg.matrix_rank(boundary - boundary[0]) < 2 or _contains_projection_pole(edges, model):
            raise ValueError("选区经过投影奇点，请检查选区和星点定位。")
        # Clip the sampled outline, not only its bounding rectangle. Both ends
        # may be outside while the middle still crosses the canvas.
        for axis, edge, sense in ((0, -.5, 1), (0, limit[0], -1),
                                  (1, -.5, 1), (1, limit[1], -1)):
            corners = []
            for a, b in zip(np.roll(boundary, 1, axis=0), boundary):
                a_in = (a[axis] - edge)*sense >= 0
                b_in = (b[axis] - edge)*sense >= 0
                if a_in != b_in:
                    corners.append(a + (b-a)*((edge-a[axis])/(b[axis]-a[axis])))
                if b_in:
                    corners.append(b)
            if len(corners) < 3:
                empty = np.zeros(2, dtype=int)
                return (empty, empty), True
            boundary = np.asarray(corners)
        x, y = (boundary - boundary[0]).T
        if abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) <= 1e-8:
            empty = np.zeros(2, dtype=int)
            return (empty, empty), True
    low = np.maximum(0, np.floor(boundary.min(axis=0)).astype(int)-1)
    high = np.minimum(size, np.ceil(boundary.max(axis=0)).astype(int)+2)
    return (low, high), clipped


def projected_box(polygon, model, size):
    box, _ = projected_region(polygon, model, size)
    return box


def _resample(polygon, source, model, source_icc, base_icc, adobe, size, cancelled, *, clip=None, box=None):
    polygon = np.asarray(polygon, dtype=float)
    low, high = projected_box(polygon, model, size) if box is None else box
    if clip is not None:
        low = np.maximum(low, clip[:2])
        high = np.minimum(high, clip[2:])
    if np.any(high <= low):
        return
    origin = np.maximum(0, np.floor(polygon.min(axis=0)).astype(int)-16)
    end = np.minimum(source.shape[1::-1], np.ceil(polygon.max(axis=0)).astype(int)+17)
    crop = normalize(source[origin[1]:end[1], origin[0]:end[0], :3])
    if source_icc != base_icc:
        crop = _convert_rgb(crop, source_icc, base_icc)
    signal, mask = _sky_signal(crop, polygon-origin, adobe)
    anchor = polygon.mean(axis=0)
    center, dx, dy = forward(anchor+np.array([[0,0],[1,0],[0,1]]), model)
    transform = np.linalg.inv(np.column_stack((dx-center,dy-center)))
    # Integrate in target pixel area, including partially covered edge pixels.
    sampling = int(np.clip(np.ceil(np.linalg.norm(transform, ord=2)), 4, 16))
    step = np.arange(sampling) / sampling + .5/sampling - .5
    support = mask.astype(np.float32)
    premultiplied = signal*support[...,None]
    for top in range(low[1], high[1], 24):
        for left in range(low[0], high[0], 48):
            check(cancelled)
            width, height = min(48,high[0]-left), min(24,high[1]-top)
            x = (np.arange(left,left+width)[:,None]+step).ravel()
            y = (np.arange(top,top+height)[:,None]+step).ravel()
            xx,yy = np.meshgrid(x,y)
            target = np.column_stack((xx.ravel(),yy.ravel()))
            points = _inverse(target,model,anchor,transform)
            valid = np.isfinite(points).all(axis=1) & (np.linalg.norm(forward(points,model)-target,axis=1)<.05)
            if not valid.all():
                raise ValueError("选区反投影未收敛，请检查选区和星点定位。")
            grid = (points-origin).reshape(*xx.shape,2).astype(np.float32)
            alpha = cv2.remap(support,grid,None,cv2.INTER_LINEAR)
            flux = cv2.remap(premultiplied,grid,None,cv2.INTER_LINEAR)
            # Subpixel point-in-polygon keeps empty target pixels completely clear.
            inside = np.zeros(len(points), dtype=bool)
            px, py = points.T
            for first, second in zip(polygon, np.roll(polygon, -1, axis=0)):
                if first[1] != second[1]:
                    crossed = (first[1] > py) != (second[1] > py)
                    edge_x = first[0] + (py-first[1])*(second[0]-first[0])/(second[1]-first[1])
                    inside ^= crossed & (px < edge_x)
            support_here = inside.reshape(xx.shape)
            alpha *= support_here
            flux *= support_here[..., None]
            yield (np.s_[top:top+height,left:left+width],
                   cv2.resize(alpha,(width,height),interpolation=cv2.INTER_AREA),
                   cv2.resize(flux,(width,height),interpolation=cv2.INTER_AREA))


def blend_signal(background, composite, layer, alpha, flux, adobe):
    # Leave holes and the panorama's feathered transparency intact in both TIFFs.
    active = (alpha > 0) & (background[...,3] == 65535)
    if not active.any():
        return
    # Normal straight-alpha layer; remove the source sky before adding the trail.
    current = composite[active,:3]
    a = alpha[active,None]
    color = _encoded(_linear(current,adobe)+flux[active]/a,
                     adobe)
    old = layer[active].astype(np.float64)
    prior = old[:,3:4]/65535
    combined = a + prior*(1-a)
    merged = (color*a+old[:,:3]*prior*(1-a))/combined
    layer[active] = np.column_stack((np.rint(merged),np.rint(combined*65535)))
    rgb = layer[active].astype(np.float64)
    composite[active,:3] = np.rint(background[active,:3]+
        (rgb[:,:3]-background[active,:3])*(rgb[:,3:4]/65535)).astype(np.uint16)


def straight_layer(base, composite, layer):
    maximum = np.iinfo(base.dtype).max
    original = base[...,:3].astype(np.float64)
    brightening = composite[...,:3].astype(np.float64)-original
    fraction = np.divide(brightening,maximum-original,out=np.zeros_like(brightening),where=original<maximum)
    opacity = np.ceil(maximum*fraction.max(axis=2)).clip(0,maximum)
    visible = opacity>0
    layer[:] = 0
    layer[...,3] = opacity
    layer[visible,:3] = np.rint(original[visible]+brightening[visible]*(maximum/opacity[visible,None])).clip(0,maximum)


def _render(project, cancelled, *, preview=False, occluded=None, outside=None, layer_only=False):
    from .stitch_meteor import check_migrated_sources
    check_migrated_sources(project)
    record = project["meteorcraft_ui"]["selected_reference"]
    if record.get("flavor") != "desktop_stitch":
        raise ValueError("请先采用本工程生成的底图。")
    chart, _, deps = geometry(record)
    reference = record["image"]
    if reference != project["reference"] or signature(reference) != record["image_signature"]:
        raise ValueError("底图已变化，请重新采用。")
    identity = base_identity(record, chart, deps)
    observed = [*deps, record["image_signature"]]
    with tifffile.TiffFile(reference) as tif:
        page = tif.pages[0]
        base_icc, name = _profile(page)
        options = tiff_color_options(page)
        linear = is_linear_srgb(page)
        base = normalize(page.asarray())
    if base.shape[2] == 3:
        base = np.dstack((base,np.full(base.shape[:2],65535,np.uint16)))
    composite = base.copy()
    layer = np.zeros_like(base)
    accepted = 0
    has_unclipped_sky = False
    sky = None
    had_visible_signal = False
    for row in project["sources"]:
        if row.get("usage") not in ("both","meteor") or not row.get("meteor_enabled",row.get("enabled",True)):
            continue
        model = row.get("stitch_alignment",{})
        chosen = [c for c in model.get("candidates",[]) if c.get("decision")=="accepted"]
        if not chosen:
            continue
        if sky is None:
            sky = target_sky.load_mask(project, formal=not preview)
        if not current_alignment(row, binding(row["path"], reference), identity):
            raise ValueError(f"{row['id']} 的定位已变化，请重新检查。")
        observed.append(row["binding"][1])
        check(cancelled)
        source = None
        for candidate in chosen:
            polygon = candidate.get("outline",candidate["source"])
            accepted += 1
            (low, high), clipped = projected_region(polygon, model, base.shape[1::-1])
            if np.any(high <= low):
                if outside is not None:
                    outside.append(f"{row['id']} · {candidate.get('id','流星')}")
                continue
            if source is None:
                with tifffile.TiffFile(row["path"]) as tif:
                    page = tif.pages[0]
                    source_icc,_ = _profile(page)
                    source = page.asarray()
            visible = False
            before_mask = after_mask = False
            for area,alpha,flux in _resample(polygon,source,model,source_icc,base_icc,
                                             name=="Adobe RGB (1998)",base.shape[1::-1],cancelled,
                                             box=(low, high)):
                if np.any(alpha > 0):
                    visible = True
                    before_mask |= bool(np.any(flux > 0))
                    alpha, flux = target_sky.clip_signal(sky, None, area, alpha, flux)
                    if not clipped and np.any(alpha > 0):
                        has_unclipped_sky = True
                    after_mask |= bool(np.any(flux > 0))
                    blend_signal(base[area], composite[area], layer[area], alpha, flux, name=="Adobe RGB (1998)")
            if not visible and not clipped:
                raise ValueError(f"{row['id']} 的选区没有覆盖输出像素。")
            had_visible_signal |= before_mask
            if occluded is not None and before_mask and not after_mask:
                occluded.append(f"{row['id']} · {candidate.get('id','流星')}")
        del source
    check(cancelled)
    if preview:
        if any(signature(item[0]) != item for item in observed):
            raise ValueError('输入在预览期间发生变化，请重新检查。')
        if layer_only:
            for top in range(0,base.shape[0],128):
                check(cancelled)
                area = slice(top,top+128)
                straight_layer(base[area],composite[area],layer[area])
            return display_pixels(layer,linear,base_icc)
        return display_pixels(composite, linear, base_icc)
    if not accepted:
        raise ValueError("请先在流星原片上确认至少一个保留选区。")
    for top in range(0, base.shape[0], 128):
        area = slice(top, top+128)
        straight_layer(base[area], composite[area], layer[area])
    if has_unclipped_sky and not layer[...,3].any() and not had_visible_signal:
        raise ValueError("选区内没有测得高于背景的轨迹信号，请检查选区。")
    return layer, composite, options, observed


def preview_composite(project, cancelled, *, occluded=None, outside=None, layer_only=False):
    return _render(project, cancelled, preview=True, occluded=occluded, outside=outside, layer_only=layer_only)


def export(project, parent, cancelled=lambda: False):
    layer, composite, options, observed = _render(project, cancelled)
    parent = Path(parent).resolve(strict=True)
    # Publish both files together while inheriting the user's output-directory permissions.
    stage = parent / (".meteor-" + uuid4().hex)
    stage.mkdir()
    names = ("流星透明层.tif", "流星合成图.tif")
    try:
        for filename,pixels in zip(names, (layer, composite)):
            check(cancelled)
            tifffile.imwrite(stage/filename,pixels,photometric="rgb",extrasamples="unassalpha",
                             compression="lzw",**options)
        check(cancelled)
        if any(signature(item[0])!=item for item in observed):
            raise ValueError("输入在导出期间发生变化，请重新核对。")
        destination = parent/("流星小样-"+uuid4().hex[:8])
        stage.rename(destination)
    finally:
        if stage.exists():
            for name in names:
                (stage/name).unlink(missing_ok=True)
            stage.rmdir()
    return destination
