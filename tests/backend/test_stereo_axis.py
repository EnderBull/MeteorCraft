"""Check that updating an axial sample preserves the other pixels and Nona metadata."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import tifffile

from meteor_align.stereo_axis import _write_pixel


class AxisStripTests(unittest.TestCase):
    def test_compressed_and_uncompressed_edge_strips_preserve_offsets_and_profile(self):
        colors = np.random.default_rng(81).integers(0, 65536, (37, 53, 4), dtype=np.uint16)
        colors[34, 26] = 0
        reference = colors.copy()
        reference[34, 26] = [29277, 28399, 29046, 65535]
        with TemporaryDirectory() as tmp:
            for compression, big in ((None, True), ('lzw', False), ('deflate', False)):
                with self.subTest(compression=compression):
                    path = Path(tmp) / '图层.tif'
                    tifffile.imwrite(path, colors, photometric='rgb', extrasamples='unassalpha',
                                     compression=compression, bigtiff=big, rowsperstrip=8,
                                     iccprofile=b'profile', extratags=[(286, '2I', 1, (13, 1), False)])
                    _write_pixel(path, 26, 34, reference[34, 26])
                    with tifffile.TiffFile(path) as tif:
                        self.assertEqual(tif.is_bigtiff, big)
                        self.assertEqual(tif.pages[0].tags[34675].value, b'profile')
                        self.assertEqual(tif.pages[0].tags['XPosition'].value, (13, 1))
                        np.testing.assert_array_equal(tif.asarray(), reference)
