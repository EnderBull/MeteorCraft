"""Regression scene in the encoded intensity values of a finished TIFF."""
import unittest

import numpy as np

from meteor_align.ha_emission import prepare_emission, prepare_star_protection


class EmissionTests(unittest.TestCase):
    def test_gradient_noise_halo_and_nebula(self):
        y, x = np.indices((240, 320))
        sky = .09 + .13 * x / 320 + .04 * (y / 240)**2
        nebula = .09 * np.exp(-.5 * (((x-140)/21)**2 + ((y-134)/31)**2))
        r2 = (x-215)**2 + (y-110)**2
        star = .65 * np.exp(-r2 / 4) + .12 * np.exp(-r2 / 100)
        noise = np.random.default_rng(123).normal(0, .004, sky.shape)
        gray = np.rint(65535 * (sky + nebula + star + noise)).astype(np.uint16)
        raw = gray.astype(np.float32) / 65535
        model = prepare_emission(gray, np.ones((60, 80), np.float32))
        on = model.sample(x, y, raw, 1)
        off = model.sample(x, y, raw, 0)
        self.assertEqual(on.dtype, np.float32)
        self.assertGreater(on[134, 140], .075)
        self.assertLess(np.quantile(on[:45], .999), .001)
        for point in ((110, 215), (110, 224)):
            self.assertLess(on[point], .05 * off[point])
        np.testing.assert_array_equal(model.sample(x[110:140], y[110:140], raw[110:140], 1),
                                      on[110:140])

    def test_manual_empty_sky_and_transparent_hole(self):
        pixels = np.full((120, 140, 2), [8000, 65535], np.uint16)
        pixels[45:80, 45:90, 0] += 7000
        pixels[:45, :60] = [65000, 0]
        y, x = np.indices(pixels.shape[:2])
        raw = pixels[..., 0].astype(np.float32) / 65535
        ignored = prepare_emission(pixels, None, [(20, 20)])
        anchored = prepare_emission(pixels, None, [(65, 60)])
        self.assertGreater(ignored.sample(x, y, raw, 1)[60, 65], .1)
        self.assertEqual(anchored.sample(x, y, raw, 1)[60, 65], 0)
        with self.assertRaises(InterruptedError):
            prepare_emission(pixels, None, cancelled=lambda: True)

    def test_blue_broadband_star_protects_its_halo(self):
        y, x = np.indices((160, 190))
        r2 = (x-95)**2 + (y-70)**2
        blue = .15 + .7 * np.exp(-r2/5) + .12 * np.exp(-r2/65)
        rgb = np.full((160, 190, 3), 9000, np.uint16)
        rgb[..., 2] = np.rint(blue * 65535)
        protect = prepare_star_protection(rgb)
        self.assertGreater(protect[70, 95], .95)
        self.assertGreater(protect[70, 103], .9)
        self.assertLess(protect[100, 145], .01)


if __name__ == '__main__':
    unittest.main()
