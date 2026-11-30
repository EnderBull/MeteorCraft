"""Local photographic adjustment preserves real coverage and high frequency."""

import unittest

import numpy as np

from meteor_align.local_projection import MercatorCanvas
from meteor_align.photographic_mask import apply, brush_at, normalize


class PhotographicMaskTest(unittest.TestCase):
    def setUp(self):
        self.canvas = MercatorCanvas([80., 20.], [-.13, -.12], .002, [128, 96], mirror_x=True)
        self.sky = np.full((96, 128, 3), 24000., np.float32)
        self.ground = np.full_like(self.sky, 14000)
        self.ground[48, 64] = 41000.
        self.ground[46:51, 70] = 8000.
        self.matte = np.ones((96, 128), np.float32)
        self.cover = np.ones((96, 128), bool)
        self.owners = np.zeros((96, 128), np.int16)
        self.probability = np.ones((96, 128), np.float32)
        self.brush = brush_at(self.canvas, [0, 0, 1, 1], [128, 96],
                              [64/127, 48/95], 38, -.7)

    def test_adjusts_low_frequency_without_a_star_halo_or_ground_edit(self):
        self.cover[:, :34] = False
        self.owners[:, 84:88] = -1
        self.matte[:28] = 0
        self.probability[:, 74:80] = .4
        self.ground[50, 68] = 65535
        image = self.ground.copy()
        back = self.ground.copy()
        record = dict(version=1, brushes=[self.brush])
        report = apply(image, self.sky, self.ground, self.matte, self.cover, self.owners,
                       self.canvas, record, terrain_sky=self.probability)
        self.assertGreater(report['changed_pixels'], 300)
        self.assertGreater(image[48, 64, 0], back[48, 64, 0])
        # The compact point and nearby sky receive nearly the same smooth offset.
        delta = image[..., 0] - back[..., 0]
        self.assertLess(abs(delta[48, 64] - delta[48, 65]), 100)
        self.assertEqual(image[50, 68, 0], 65535)
        safe = self.cover & (self.owners >= 0) & (self.matte > 0) & (self.probability > .70)
        np.testing.assert_array_equal(image[~safe], back[~safe])
        self.assertTrue(np.all(self.matte[28:] == 1))
        self.assertEqual(image[95, 127, 0], back[95, 127, 0])

    def test_colour_adjustment_has_a_monotone_shoulder_and_no_new_saturation(self):
        from meteor_align.photographic_mask import _apply_highlight_shoulder

        values = np.arange(40960, 65536, dtype=np.float32)
        levels = np.stack([values, values - 1500, values - 3400], axis=1)
        amount = np.tile(np.array([6800., 7000., -3800.], np.float32), (len(levels), 1))
        applied = _apply_highlight_shoulder(levels, amount.copy())
        self.assertTrue(np.all(np.diff(applied, axis=0) >= 0))
        self.assertTrue(np.all(np.rint(applied)[levels < 65534.5] < 65535))
        self.assertEqual(applied[-1, 0], 65535)
        np.testing.assert_array_equal(applied[0], levels[0] + amount[0])
        # The darkening fades continuously across the previous hard cutoff.
        dark = _apply_highlight_shoulder(values, np.full_like(values, -5000))
        self.assertEqual(dark[-1], 65535)
        self.assertLess(np.diff(dark).max(), 3.)

    def test_automatic_and_no_shared_pixels_are_exact_noops(self):
        base = self.ground.copy()
        for record, cover in ((None, self.cover),
                              (dict(version=1, brushes=[self.brush]), ~self.cover)):
            image = base.copy()
            report = apply(image, self.sky, self.ground, self.matte, cover, self.owners,
                           self.canvas, record, terrain_sky=self.probability)
            self.assertEqual(report['changed_pixels'], 0)
            self.assertEqual(report['shared_pixels'], 0)
            np.testing.assert_array_equal(image, base)

    def test_dense_native_star_field_retains_the_preview_scale_colour_estimate(self):
        from meteor_align.photographic_mask import _low_frequency

        scale = 8
        size = 256
        sky = np.full((size, size, 3), 24000., np.float32)
        ground = np.full_like(sky, 12000.)
        sky[::3, ::5] += 24000
        ground[1::3, 2::5] += 20000
        valid = np.ones((size, size), bool)
        expected = size // scale

        def proxy(pixels):
            return pixels.reshape(expected, scale, expected, scale, 3).mean(axis=(1, 3))

        preview, preview_fade = _low_frequency(proxy(sky), proxy(ground),
                                                np.ones((expected, expected), bool), 5., 1)
        native, native_fade = _low_frequency(sky, ground, valid, 5. * scale, scale)
        self.assertGreater(native_fade[128, 128], .99)
        self.assertGreater(preview_fade[16, 16], .99)
        self.assertLess(native[128, 128, 0], -11000)
        self.assertAlmostEqual(native[128, 128, 0], preview[16, 16, 0], delta=100)

    def test_record_validates_finite_bounded_brushes(self):
        self.assertIsNone(normalize(dict(version=1, brushes=[])))
        invalid = ({**self.brush, 'radius_rad': 10**2000}, {**self.brush, 'bias': float('nan')},
                   {**self.brush, 'direction': [0., 0., 0.]})
        for brush in invalid:
            with self.assertRaises(ValueError):
                normalize(dict(version=1, brushes=[brush]))
