"""Native TIFF window reads and inspection geometry without a panorama recipe."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import tifffile

from meteor_align.detail_cache import read_window
from meteor_align.detail_render import inspection_center, inspection_pixels
from meteor_align.local_framing import FramedCanvas
from meteor_align.panorama import StereoCanvas


class NativeContextTests(unittest.TestCase):
    def setUp(self):
        self.canvas = StereoCanvas([0, 0], [-.32, -.32], .001, [640, 640])

    def test_same_sky_point_keeps_native_center_across_overview_sizes(self):
        base = self.canvas
        for layout in ({}, dict(rotation=23, left=9, bottom=7)):
            native = FramedCanvas(base, layout)
            sky = native.pixel_to_sky_points([[251.2, 302.8]])[0]
            for width in (1000, 1200, 1600):
                overview = FramedCanvas(StereoCanvas(base.center, base.origin, base.scale * 639 / (width - 1),
                                                   [width, width]), layout)
                uv = overview.sky_to_pixel_points([sky])[0] / (np.asarray(overview.size) - 1)
                selected = overview.pixel_to_sky_points([uv * (np.asarray(overview.size) - 1)])[0]
                np.testing.assert_array_equal(inspection_center(native, dict(point=uv, sky=selected)),
                                              [251.5, 302.5])

    def test_compressed_strip_and_tile_windows_keep_native_pixels_and_transparent_padding(self):
        yy, xx = np.mgrid[:640, :640]
        rgba = np.zeros((640, 640, 4), np.uint16)
        rgba[:, :, :3] = 10000 + xx[:, :, None] * 25 + yy[:, :, None] * 9
        rgba[:, :, 3] = 65535
        rgba[:20] = 0
        with TemporaryDirectory(dir=os.environ.get("METEORCRAFT_TEST_CACHE_ROOT")) as temporary:
            for storage in (dict(rowsperstrip=17), dict(tile=(32, 32))):
                path = Path(temporary) / "compressed.tif"
                tifffile.imwrite(path, rgba, compression="deflate", photometric="rgb",
                                 extrasamples="unassalpha", **storage)
                np.testing.assert_array_equal(read_window(path, (31, 14, 83, 74)), rgba[14:74, 31:83])
                for point in ([.5, .5], [.4, .4], [0., 0.]):
                    center = inspection_center(self.canvas, {"point": point})
                    tile = inspection_pixels(self.canvas, center, lambda box: read_window(path, box))
                    left, top = np.floor(np.array(point) * 639 - 255).astype(int)
                    ys, xs = np.mgrid[top:top + 512, left:left + 512]
                    valid = (ys >= 0) & (xs >= 0) & (ys < 640) & (xs < 640)
                    expected = np.zeros((512, 512, 4), np.uint16)
                    expected[valid] = rgba[ys[valid], xs[valid]]
                    np.testing.assert_array_equal(tile, expected)
