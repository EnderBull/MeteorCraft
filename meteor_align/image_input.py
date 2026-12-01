"""Read-only TIFF input contract: normalize integer samples once, in memory."""
import numpy as np
import tifffile

INPUT_VERSION = 'rgb-tiff-u8-u16-v1'


def validate_page(page, allow_alpha=True, *, allow_associated=False):
    shape = page.shape
    if page.dtype not in (np.dtype('uint8'), np.dtype('uint16')):
        raise ValueError('输入格式不支持：需要 8 位或 16 位整数 TIFF')
    if len(shape) != 3 or shape[-1] not in ((3, 4) if allow_alpha else (3,)) or int(page.photometric) != 2:
        raise ValueError('输入格式不支持：需要 RGB TIFF' + ('（可带透明通道）' if allow_alpha else '，不能使用灰度或透明图'))
    orientation = page.tags.get(274)
    if orientation and int(orientation.value) != 1:
        raise ValueError('输入朝向不支持：请先将照片保存为正常像素朝向，软件不会静默旋转坐标')
    if shape[-1] == 4 and page.extrasamples != (tifffile.EXTRASAMPLE.UNASSALPHA,):
        if not allow_associated:
            raise ValueError('透明 TIFF 必须使用直通 Alpha')
        if not associated_alpha(page):
            raise ValueError('TIFF 第四通道须明确标记为直通或预乘 Alpha')
    return shape


def associated_alpha(page):
    return page.extrasamples == (tifffile.EXTRASAMPLE.ASSOCALPHA,)


def normalize(image, *, associated=False):
    """Return native uint16, converting associated colors to straight only once."""
    dtype = image.dtype.newbyteorder('=')
    if dtype == np.uint8:
        pixels = image.astype(np.uint16)
        pixels *= 257
    elif dtype == np.uint16:
        pixels = image.astype(np.uint16, copy=associated)
    else:
        raise ValueError('输入格式不支持：需要 8 位或 16 位整数 TIFF')
    if associated:
        # Work on a private buffer. A full panorama may be read-only mapped.
        rows = max(1, 262144 // pixels.shape[1])
        for top in range(0, len(pixels), rows):
            band = pixels[top:top + rows]
            rgb, alpha = band[..., :3], band[..., 3]
            rgb[alpha == 0] = 0
            partial = (alpha > 0) & (alpha < 65535)
            if partial.any():
                a = alpha[partial, None].astype(np.uint32)
                straight = (rgb[partial].astype(np.uint32) * 65535 + a // 2) // a
                rgb[partial] = np.minimum(straight, 65535)
    return pixels


def read_image(path, allow_alpha=True):
    with tifffile.TiffFile(path) as image:
        page = image.pages[0]
        validate_page(page, allow_alpha, allow_associated=True)
        return normalize(page.asarray(), associated=associated_alpha(page))
