"""Colour support distinguishes photographed sky from the padded silhouette."""
import unittest

import numpy as np

from meteor_align.render_sampling import ground_colour_support, sample_region


class GroundColourSupportTests(unittest.TestCase):
    def test_rescues_sky_colour_without_replacing_the_silhouette_or_alpha(self):
        h, w = 64, 96
        original = np.full((h, w, 3), 24000, dtype=np.uint16)
        original[31:48, 46] = 11000
        original[20, 48] = 65535
        probability = np.ones((h, w), dtype=np.float32)
        probability[52:] = 0.
        # The padded rendering mask covers both sky and the original branches.
        matte = np.zeros_like(probability)
        matte[15:] = 1.
        y, x = np.mgrid[:h, :w]
        points = np.stack((x, y), axis=-1).astype(np.float32)
        offset = (0., 0., 0.)
        sky_offset = (3000., -1000., 500.)

        def render(strength, support=None):
            return sample_region(original, matte, points, offset,
                                 color_strength=strength, color_matte=matte,
                                 sky_offset=sky_offset, ground_support=support)

        baseline, old_edge, old_alpha = render(1.)
        support = ground_colour_support(original, probability)
        result, new_edge, new_alpha = render(1., support)
        np.testing.assert_array_equal(new_edge, old_edge)
        np.testing.assert_array_equal(new_alpha, old_alpha)
        np.testing.assert_array_equal(result[25, 48], original[25, 48] + sky_offset)
        np.testing.assert_array_equal(result[31:48, 46], baseline[31:48, 46])
        np.testing.assert_array_equal(result[20, 48], baseline[20, 48])
        np.testing.assert_array_equal(result[52:], baseline[52:])
        np.testing.assert_array_equal(render(0., support)[0], render(0.)[0])


if __name__ == "__main__":
    unittest.main()
