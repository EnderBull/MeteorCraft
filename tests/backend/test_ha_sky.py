from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from meteor_align import ha_sky


class HaSkyTests(unittest.TestCase):
    def test_both_ends_and_rotated_source_without_model(self):
        image = np.full((300, 220), 20000, np.uint16)
        image[:53] = 2500
        image[-65:] = 1800
        rng = np.random.default_rng(231)
        y = rng.integers(54, 232, 2200)
        x = rng.integers(0, 220, len(y))
        image[y, x] = 56000
        rgba = np.full((*image.shape, 4), 65535, np.uint16)
        rgba[..., 0] = image
        rgba[149:156, 105:110, 3] = 0
        with patch.object(ha_sky.sky_segment, 'MODEL', Path('unavailable-sky-model.onnx')):
            base = ha_sky.sky_map(np.repeat(image[..., None], 3, axis=2), role='base')
            source = ha_sky.sky_map(np.rot90(rgba), role='ha')
        self.assertEqual(source.dtype, np.float32)
        source = np.rot90(source, -1)
        for field in (base, source):
            self.assertEqual(field[20].max(), 0)
            self.assertEqual(field[-30].max(), 0)
            self.assertEqual(field[120].min(), 1)
        self.assertEqual(source[152, 108], 0)

    def test_bilinear_pixel_centres_and_exterior(self):
        field = np.array([[0, 1], [0, 1]], dtype=np.float32)
        x = np.array([0., .5, 1.5, 2.5, 3., -1., 4., np.nan])
        result = ha_sky.sample_map(field, x, 1.5, (4, 4))
        np.testing.assert_array_equal(result, [0., 0., .5, 1., 1., 0., 0., 0.])
