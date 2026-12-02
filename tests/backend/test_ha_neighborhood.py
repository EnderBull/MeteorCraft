"""An incorrect coarse prediction must be checked against both stellar neighborhoods."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
import tifffile
from scipy.spatial import cKDTree

from meteor_align.ha_neighborhood import verified_pairs


class NeighborhoodTest(unittest.TestCase):
    def test_gray_source_recovers_red_stars_outside_initial_eight_pixels(self):
        rng = np.random.default_rng(654)
        stars = np.zeros((1050, 1250), dtype=np.float32)
        positions = rng.integers([5, 5], [1045, 1245], size=(3000, 2))
        nearest = cKDTree(positions).query(positions, k=2)[0][:, 1]
        y, x = positions[nearest > 12].T
        stars[y, x] = rng.uniform(7000, 60000, len(x))
        source = cv2.GaussianBlur(stars, (7, 7), 1.2).astype(np.uint16)
        shift = np.array([14, -10])
        red = np.roll(source, shift[::-1], axis=(0, 1))
        unrelated = np.fliplr(source)
        with TemporaryDirectory() as temp:
            gray, rgb = Path(temp) / 'gray.tif', Path(temp) / 'reference.tif'
            tifffile.imwrite(gray, source)
            tifffile.imwrite(rgb, np.stack([red, unrelated, unrelated], axis=2), photometric='rgb')
            training, targets, held, checked = verified_pairs(
                gray, rgb, lambda points: points, [], lambda: False)
        self.assertGreater(len(training), 30)
        self.assertGreater(len(held), 8)
        for points, matches in ((training, targets), (held, checked)):
            np.testing.assert_allclose(matches - points, np.broadcast_to(shift, matches.shape), atol=.001)


if __name__ == '__main__':
    unittest.main()
