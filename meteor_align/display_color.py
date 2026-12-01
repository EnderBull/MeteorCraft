"""Encode display copies of TIFF pixels with a confirmed linear sRGB transfer."""
from datetime import datetime
import io
import json
import struct

import numpy as np
import tifffile
from PIL import ImageCms

from .imagecodecs_runtime import require_codec
from .meteor_background import linear_to_srgb


LINEAR_METADATA = dict(producer='meteor_align_local_v1', color_encoding='linear_srgb')
_RAW_LINEAR_PROCESSING = 'camera white balance; linear sRGB primaries; no auto brightness; no rotation'
_SAMPLE_VALUES = np.arange(65536, dtype=np.float32)
_DIRECT_8 = np.rint(_SAMPLE_VALUES / 257).astype(np.uint8)
_LINEAR_8 = np.rint(linear_to_srgb(_SAMPLE_VALUES / 65535) * 255).astype(np.uint8)
del _SAMPLE_VALUES


def is_linear_srgb(page):
    if page.tags.get(34675) is not None:
        return False
    try:
        metadata = json.loads(page.description or '{}')
    except ValueError:
        return False
    return isinstance(metadata, dict) and (
        metadata.get('processing') == _RAW_LINEAR_PROCESSING
        or all(metadata.get(key) == value for key, value in LINEAR_METADATA.items())
    )


def matching_blend_profiles(first, second):
    """Accept standard sRGB profiles that differ solely in creation time."""
    if first == second:
        return True
    if not (isinstance(first, bytes) and isinstance(second, bytes)):
        return False
    # ICC.1 §7.2.8 reserves bytes 24–35 for the creation timestamp.
    if (len(first) < 132 or int.from_bytes(first[:4], 'big') != len(first)
            or first[36:40] != b'acsp' or first[:24] != second[:24] or first[36:] != second[36:]):
        return False
    tag_count = int.from_bytes(first[128:132], 'big')
    tag_table_end = 132 + 12 * tag_count
    if tag_table_end > len(first):
        return False
    for position in range(132, tag_table_end, 12):
        offset, length = struct.unpack_from('>II', first, position + 4)
        if offset < tag_table_end or length < 8 or offset + length > len(first):
            return False
    target = ImageCms.createProfile('sRGB')
    for data in (first, second):
        try:
            datetime(*struct.unpack('>6H', data[24:36]))
            profile = ImageCms.ImageCmsProfile(io.BytesIO(data))
            if (profile.profile.xcolor_space.strip() != 'RGB'
                    or ImageCms.getProfileDescription(profile).strip() not in ('sRGB built-in', 'sRGB IEC61966-2.1')):
                return False
            # The profile description is read lazily by LittleCMS and cannot
            # establish whether its RGB transforms are usable.
            ImageCms.buildTransformFromOpenProfiles(profile, target, 'RGB', 'RGB')
        except (ValueError, OSError, TypeError, ImageCms.PyCMSError):
            return False
    return True


def tiff_color_options(page):
    """Carry known color metadata through a pixel-domain TIFF resample."""
    icc = page.tags.get(34675)
    return dict(
        metadata=LINEAR_METADATA if is_linear_srgb(page) else None,
        extratags=[] if icc is None else [(34675, 'B', len(icc.value), icc.value, False)],
    )


def tiff_is_linear_srgb(path):
    with tifffile.TiffFile(path) as image:
        return is_linear_srgb(image.pages[0])


def embedded_profile(path):
    with tifffile.TiffFile(path) as image:
        tag = image.pages[0].tags.get(34675)
        return tag.value if tag else None


def display_pixels(pixels, linear, profile=None):
    """Convert 16-bit RGB(A) to display RGB(A), independently quantizing alpha."""
    if profile:
        source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
        if ImageCms.getProfileDescription(source).strip() == 'Adobe RGB (1998)':
            imagecodecs = require_codec('CMS')
            target = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
            display = np.empty(pixels.shape, dtype=np.uint8)
            display[..., :3] = imagecodecs.cms_transform(
                np.ascontiguousarray(pixels[..., :3]), profile, target,
                colorspace='RGB', outcolorspace='RGB', outdtype='uint8',
                intent=imagecodecs.CMS.INTENT.RELATIVE_COLORIMETRIC)
            display[..., 3:] = _DIRECT_8[pixels[..., 3:]]
            return display
    if not linear:
        return _DIRECT_8[pixels]
    display = np.empty(pixels.shape, dtype=np.uint8)
    display[..., :3] = _LINEAR_8[pixels[..., :3]]
    display[..., 3:] = _DIRECT_8[pixels[..., 3:]]
    return display
