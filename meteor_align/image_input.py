"""Read-only TIFF input contract: normalize integer samples once, in memory."""
import numpy as np
import tifffile

INPUT_VERSION = 'rgb-tiff-u8-u16-v1'


def validate_page(page, allow_alpha=True):
    shape = page.shape
    if page.dtype not in (np.dtype('uint8'), np.dtype('uint16')):
        raise ValueError('输入格式不支持：需要 8 位或 16 位整数 TIFF')
    if len(shape) != 3 or shape[-1] not in ((3, 4) if allow_alpha else (3,)) or int(page.photometric) != 2:
        raise ValueError('输入格式不支持：需要 RGB TIFF' + ('（可带透明通道）' if allow_alpha else '，不能使用灰度或透明图'))
    orientation = page.tags.get(274)
    if orientation and int(orientation.value) != 1:
        raise ValueError('输入朝向不支持：请先将照片保存为正常像素朝向，软件不会静默旋转坐标')
    if shape[-1] == 4 and tuple(map(int, page.extrasamples)) != (2,):
        raise ValueError('透明 TIFF 必须使用直通 Alpha')
    return shape


def normalize(image):
    if image.dtype == np.uint8:
        return image.astype(np.uint16) * 257
    if image.dtype != np.uint16:
        raise ValueError('输入格式不支持：需要 8 位或 16 位整数 TIFF')
    return image


def read_image(path, allow_alpha=True):
    with tifffile.TiffFile(path) as image:
        page = image.pages[0]
        validate_page(page, allow_alpha)
        return normalize(page.asarray())
