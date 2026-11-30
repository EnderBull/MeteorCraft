from .image_input import normalize, validate_page, read_image
"""Bounded review pointers and read-only TIFF mapping; no copies of originals."""
from pathlib import Path
import json,hashlib
import tifffile
import numpy as np
from .project import signature
from .storage import cache_file, save_cache_index

def read_pixels(path):
    with tifffile.TiffFile(path) as image:validate_page(image.pages[0])
    try:return normalize(tifffile.memmap(path,mode='r'))
    except (ValueError,OSError):return read_image(path)

def _native_order(pixels):
    """Convert only the provided samples. Preserve native-order views."""
    return pixels.astype(pixels.dtype.newbyteorder('='), copy=False)


def read_window(path, box, *, channel=None):
    """Read an in-bounds pixel rectangle, optionally retaining one channel."""
    left,top,right,bottom=box
    with tifffile.TiffFile(path) as image:
        page=image.pages[0]
        height,width,channels=validate_page(page)
        if not (0<=left<right<=width and 0<=top<bottom<=height):
            raise ValueError('局部像素范围超出原图')
        if channel is not None and not 0 <= channel < channels:
            raise ValueError('来源颜色通道超出原图')
        if page.is_memmappable:
            pixels = tifffile.memmap(path, mode='r')[top:bottom, left:right]
            return normalize(_native_order(pixels if channel is None else pixels[:, :, channel]))
        tw,th=(page.tilewidth,page.tilelength) if page.is_tiled else (width,page.rowsperstrip)
        columns=(width+tw-1)//tw
        shape = (bottom - top, right - left)
        if channel is None:
            shape += (channels,)
        output = np.zeros(shape, page.dtype)
        for row in range(top//th,(bottom-1)//th+1):
            for col in range(left//tw,(right-1)//tw+1):
                index=row*columns+col
                offset,length=page.dataoffsets[index],page.databytecounts[index]
                if not offset or not length:
                    continue
                image.filehandle.seek(offset)
                segment,_,_=page.decode(image.filehandle.read(length),index,jpegtables=page.jpegtables)
                x,y=col*tw,row*th
                x0,y0=max(left,x),max(top,y)
                x1,y1=min(right,x+tw),min(bottom,y+th)
                pixels = segment[0, y0-y:y1-y, x0-x:x1-x]
                output[y0-top:y1-top, x0-left:x1-left] = pixels if channel is None else pixels[:, :, channel]
        return normalize(output)
