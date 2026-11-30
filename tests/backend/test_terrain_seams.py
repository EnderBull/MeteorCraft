import unittest

import numpy as np

from meteor_align.automatic_seams import (
    _exclude_incompatible_neighbors, reject_detail_components, terrain_candidates,
)


class TerrainSeams(unittest.TestCase):
    def setUp(self):
        self.y, self.x = np.mgrid[:64, :64]
        self.owner = (self.y >= 36).astype(np.int16)
        self.owner[29:36, 27:39] = 1
        images = [np.where(self.y < ridge, .45, .13) for ridge in (32, 28)]
        self.images = np.repeat(np.stack(images)[..., None], 3, axis=3).astype(np.float32) * 65535
        self.support = np.ones(self.images.shape[:3], bool)
        self.alpha = np.ones(self.owner.shape, np.float32)
        self.protected = np.zeros(self.owner.shape, bool)

    def proposals(self):
        return terrain_candidates(self.images, self.support, self.owner, self.alpha, self.protected)

    def test_shifted_source_edges_with_connected_owner_tongue(self):
        candidate = self.proposals()
        updated = np.where(candidate >= 0, candidate, self.owner)

        def ridge(owner):
            ground = self.images[owner, self.y, self.x, 0]
            return np.diff(ground, axis=0).argmin(axis=0)

        self.assertEqual(set(ridge(self.owner)), {28, 31})
        self.assertEqual(set(ridge(updated)), {31})
        self.assertTrue((updated[29:32, 27:39] == 0).all())

    def test_flat_and_constant_exposure_are_not_structural_disagreements(self):
        self.images[1] = self.images[0] + 16000
        self.assertFalse((self.proposals() >= 0).any())
        self.images[0].fill(8000)
        self.images[1].fill(50000)
        self.assertFalse((self.proposals() >= 0).any())

    def test_protection_third_source_hole_and_insufficient_support(self):
        self.protected[29, 29] = True
        self.alpha[29, 30] = 0
        self.owner[29, 31] = -1
        self.owner[29, 34] = 2
        self.support[0, 29, 35] = False
        self.images = np.concatenate((self.images, self.images[1:2]))
        self.support = np.concatenate((self.support, self.support[1:2]))
        candidate = self.proposals()
        self.assertTrue((candidate >= 0).any())
        self.assertTrue((candidate[29, 29:36] == -1).all())
        self.assertTrue((candidate[[28, 30]][:, [31, 34]] == -1).all())

    def test_adjacent_proposals_from_different_pairs_cannot_form_a_third_seam(self):
        owner = np.zeros((3, 8), np.int16)
        owner[2, 6] = 1
        candidate = np.full_like(owner, -1)
        candidate[0, 1:3] = [1, 2]
        candidate[0:2, 4] = [1, 2]
        candidate[2, 5:7] = [1, 0]
        updated = _exclude_incompatible_neighbors(owner, candidate)
        self.assertTrue((updated[0, 1:3] == -1).all())
        self.assertTrue((updated[0:2, 4] == -1).all())
        self.assertEqual(updated[2, 5:7].tolist(), [1, 0])

    def test_compact_detail_restores_the_whole_local_pair_only(self):
        owner = np.zeros((32, 48), np.int16)
        candidate = np.full_like(owner, -1)
        candidate[10:15, 8:12] = 1
        owner[15, 16] = 1
        candidate[15, 16] = 0
        candidate[9:16, 31:35] = 1
        candidate[15, 17] = 2
        unsafe = np.zeros_like(owner, bool)
        unsafe[12, 9] = True
        rejected = reject_detail_components(owner, candidate, unsafe)
        self.assertTrue(rejected[10:15, 8:12].all())
        self.assertTrue(rejected[15, 16])
        self.assertFalse(rejected[9:16, 31:35].any())
        self.assertFalse(rejected[15, 17])

if __name__ == '__main__':
    unittest.main()
