import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from meteor_align.scene_graph import (
    camera_rays,
    descriptor_pairs,
    guided_ground_edge,
    pair_matches,
)


class GroundRematchingTests(unittest.TestCase):
    size = (3000, 2000)
    intrinsics = (2900., 1500., 1000.)

    def setUp(self):
        self.random = np.random.default_rng(721)
        cv2.setRNGSeed(0)

    def features(self):
        fy, fx = np.mgrid[:42, :57]
        points = np.column_stack((fx.ravel(), fy.ravel())) * 18. + [920., 620.]
        points += self.random.uniform(-1, 1, points.shape)
        rotation = Rotation.from_euler('xyz', [2, -8, 1], degrees=True).as_matrix()
        rays = camera_rays(points, self.intrinsics) @ rotation.T
        f, cx, cy = self.intrinsics
        targets = np.column_stack((f*rays[:,0]/rays[:,2]+cx, -f*rays[:,1]/rays[:,2]+cy))
        targets += self.random.normal(0, .25, targets.shape)
        descriptors = self.random.uniform(0, 100, (len(points), 32)).astype('float32')
        return points, targets, descriptors, rotation

    def test_descriptor_rematch_recovers_rotation_despite_global_distractors(self):
        points, targets, descriptors, rotation = self.features()
        # The same distractor descriptors occur at unrelated image positions.
        # They are unambiguous globally and fail the legacy homography holdout.
        false_a = self.random.uniform([10, 10], [2980, 350], (2900, 2))
        false_b = self.random.uniform([20, 1650], [2980, 1990], (2900, 2))
        fake = self.random.uniform(0, 100, (len(false_a), 32)).astype('float32')
        a = (np.r_[points, false_a], np.r_[descriptors, fake], self.size)
        b = (np.r_[targets, false_b], np.r_[descriptors, fake], self.size)
        candidates = descriptor_pairs(a, b)
        with self.assertRaisesRegex(ValueError, '保留对应支持不足'):
            pair_matches(a, b, 12., candidates)

        fitted, train_independent_a, train_independent_b, report = guided_ground_edge(
            a, b, self.intrinsics, candidates
        )

        np.testing.assert_allclose(fitted, rotation, atol=2e-4)
        self.assertEqual(len(train_independent_a), len(train_independent_b))
        self.assertGreaterEqual(report['joint_support'], .65)
        self.assertGreaterEqual(report['check_count'], 12)
        self.assertGreaterEqual(report['validation_separated_count'], report['check_count'])
        self.assertLess(report['p95_deg'], .03)

    def test_repeated_texture_is_rejected_even_if_coarse_geometry_fits(self):
        points, targets, descriptors, _ = self.features()
        pairs = np.column_stack((np.arange(len(points)), np.arange(len(points))))
        repeated = np.ones_like(descriptors)
        a = (points, repeated, self.size)
        b = (targets, repeated, self.size)
        with self.assertRaisesRegex(ValueError, '双向对应不足'):
            guided_ground_edge(a, b, self.intrinsics, pairs)

    def test_a_projective_shear_cannot_pose_as_camera_rotation(self):
        points, targets, descriptors, _ = self.features()
        targets[:,0] += (points[:,1]-1000) * .3
        pairs = np.column_stack((np.arange(len(points)), np.arange(len(points))))
        with self.assertRaises(ValueError):
            guided_ground_edge(
                (points, descriptors, self.size),
                (targets, descriptors, self.size), self.intrinsics, pairs
            )
