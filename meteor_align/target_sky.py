"""A grayscale matte in the adopted panorama's cropped pixel grid."""
from base64 import b64decode, b64encode
from copy import deepcopy
from hashlib import sha256
from io import BytesIO

import cv2
import numpy as np
from PIL import Image


def _identity(record):
    return [record["image_signature"], record["stitch_geometry"]]


def matches(project):
    meta = project["meteorcraft_ui"]
    record = meta["selected_reference"]
    mask = meta.get("target_sky_mask")
    return isinstance(mask, dict) and mask.get("base") == _identity(record)


def _decode(data, size):
    with Image.open(BytesIO(data)) as image:
        if image.format != "PNG" or image.mode not in ("1", "L") or image.size != tuple(size):
            raise ValueError(f"请选择与已采用底图同尺寸的灰度 PNG（{size[0]} × {size[1]}）。白色为天空，黑色为前景。")
        return np.array(image.convert("L"))


def reviewed_mask(record, data):
    _decode(data, record["size"])
    return dict(base=deepcopy(_identity(record)), digest=sha256(data).hexdigest(), png=b64encode(data).decode("ascii"))


def png_bytes(pixels):
    stream = BytesIO()
    Image.fromarray(pixels).save(stream, format="PNG")
    return stream.getvalue()


def automatic_mask(record, matte, uncertain):
    result = reviewed_mask(record, png_bytes(matte))
    flags = png_bytes(uncertain)
    result.update(origin="auto_v1", uncertain=b64encode(flags).decode("ascii"),
                  uncertain_digest=sha256(flags).hexdigest())
    return result


def review_flags(record, mask):
    if "origin" not in mask:
        return None
    if mask["origin"] != "auto_v1":
        raise ValueError("天空遮罩版本无法识别，请重新生成或导入。")
    data = b64decode(mask["uncertain"], validate=True)
    if sha256(data).hexdigest() != mask["uncertain_digest"]:
        raise ValueError("天空遮罩复核记录损坏，请重新生成或导入。")
    return _decode(data, record["size"])


def review_regions(project, flags, *, include_clear=False):
    """Include the interpolation margin and curved mapped edges of each retained track."""
    from .stitch_meteor_layer import projected_box
    if flags is None and not include_clear:
        return []
    regions = []
    for row in project.get("sources", ()):
        if row.get("usage") not in ("meteor", "both") or not row.get("meteor_enabled", row.get("enabled", True)):
            continue
        model = row.get("stitch_alignment") or {}
        for candidate in model.get("candidates", ()):
            if candidate.get("decision") != "accepted":
                continue
            polygon = candidate.get("outline", candidate["source"])
            size = flags.shape[::-1] if flags is not None else project["meteorcraft_ui"]["selected_reference"]["size"]
            (l,t),(r,b) = projected_box(polygon, model, size)
            if r <= l or b <= t:
                continue
            if include_clear or flags[t:b,l:r].any():
                regions.append((row["id"], (int(l),int(t),int(r),int(b))))
    return regions


def load_mask(project, *, formal=False):
    metadata = project["meteorcraft_ui"]
    record = metadata["selected_reference"]
    mask = metadata.get("target_sky_mask")
    if not matches(project):
        raise ValueError("这版底图的天空遮罩尚未就绪，请在流星处理页查看生成状态。")
    data = b64decode(mask["png"], validate=True)
    if sha256(data).hexdigest() != mask["digest"]:
        raise ValueError("已保存的天空遮罩损坏，请重新导入。")
    review_flags(record, mask)  # Validate persisted advisory metadata, without gating export.
    return _decode(data, record["size"])


def coordinates(composition, size):
    from . import desktop_stitch as stitch
    from .desktop_framing import unpack
    _, local = unpack(composition)
    if local:
        saved = np.array(local["target"]["size"])
        pitch = saved[0]/size[0]
        return pitch, (saved-1-(np.array(size)-1)*pitch)/2
    line, crop, *_ = stitch._composition_parts(composition)
    _, w, h, _ = stitch._panorama_fields(line)
    canvas, origin = stitch._export_canvas(line, crop, size)
    scale = w / canvas[0]
    offset = (np.array(origin) + .5 - np.array(canvas)/2)*scale + np.array([w,h])/2 - .5 - [crop[0], crop[2]]
    return scale, offset


def clip_signal(mask, transform, area, alpha, flux):
    ys, xs = area
    if transform is None:
        coverage = mask[area]
    else:
        scale, offset = transform
        x = np.arange(xs.start, xs.stop)*scale + offset[0]
        y = np.arange(ys.start, ys.stop)*scale + offset[1]
        xx, yy = np.meshgrid(x.astype(np.float32), y.astype(np.float32))
        coverage = cv2.remap(mask, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    weight = coverage.astype(np.float32)/255
    return alpha*weight, flux*weight[..., None]
