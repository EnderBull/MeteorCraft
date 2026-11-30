"""Read-only TIFF alpha audit; distinguish interior holes from boundary gaps.

This measures the final composite, not a terrain layer's unfilled requests.
It does not identify which gaps are photographically recoverable.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tifffile


def inspect(path):
    pixels = tifffile.memmap(path, mode='r')
    try:
        if pixels.ndim != 3 or pixels.shape[2] != 4:
            raise ValueError('Expected a four-channel TIFF with alpha')
        with tifffile.TiffFile(path) as image:
            if tuple(map(int, image.pages[0].extrasamples)) != (2,):
                raise ValueError('Expected unassociated alpha')
        height, width = pixels.shape[:2]
        _, labels, stats, centers = cv2.connectedComponentsWithStats(
            (pixels[:, :, 3] == 0).astype(np.uint8), connectivity=8)
        del labels
        interior, boundary = [], []
        for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
            record = dict(box_xywh=list(map(int, (x, y, w, h))),
                          pixels=int(area), center=centers[index].tolist())
            touches = x == 0 or y == 0 or x + w == width or y + h == height
            (boundary if touches else interior).append(record)
        return dict(source=str(path.resolve()), size=[width, height],
                    scope=__doc__, interior_zero_pixels=sum(r['pixels'] for r in interior),
                    interior=sorted(interior, key=lambda r: -r['pixels']),
                    boundary=sorted(boundary, key=lambda r: -r['pixels']))
    finally:
        pixels._mmap.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tiff', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = inspect(args.tiff)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(dict(interior_components=len(result['interior']),
                          interior_zero_pixels=result['interior_zero_pixels'],
                          boundary_components=len(result['boundary']))))
