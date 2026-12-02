"""A saved warp must align unseen native pixels identically across render strips."""
import json
import unittest

import numpy as np

from meteor_align.ha_local_warp import fit_local_warp, inverse_local, InsufficientCoverage


class LocalWarpTest(unittest.TestCase):
    def test_saved_grid_and_off_footprint(self):
        training = np.stack(np.meshgrid(np.arange(80, 900, 80), np.arange(80, 720, 80)),
                            axis=-1).reshape(-1, 2)
        held = training[::3] + 9
        def actual(p):
            return p + np.column_stack((8 + .008*p[:, 1], -6 + .007*p[:, 0]))
        model, metrics = fit_local_warp(lambda p: p, (1000, 800), (1100, 900),
                                        training, actual(training), held, actual(held),
                                        2.5, lambda: False)
        self.assertEqual(metrics['correction_method'], 'local')
        restored = json.loads(json.dumps(model))
        for batch in np.array_split(held, 3):
            result = np.column_stack(inverse_local(restored, *actual(batch).T))
            np.testing.assert_allclose(result, batch, atol=.001)
        self.assertEqual(inverse_local(restored, 0, 0)[0], -1)

    def test_full_source_extent_and_damaged_payload(self):
        train = np.stack(np.meshgrid(np.arange(30,180,15),np.arange(30,180,15)),
                         axis=-1).reshape(-1,2)
        held = train[::4]+3
        forward = lambda p: p+20
        model, metrics = fit_local_warp(forward,(201,201),(260,260), train,
                                        forward(train),held,forward(held),3.,lambda:False)
        edges = np.array([[0,0],[200,200],[1,198],[200,0],[0,200]])
        result = np.column_stack(inverse_local(model,*forward(edges).T))
        np.testing.assert_allclose(result,edges,atol=.001)
        self.assertEqual(metrics['correction_method'], 'coarse')
        with self.assertRaises(ValueError):
            inverse_local({**model,'shape':[999999,999999]},30,30)

    def test_small_sample(self):
        points = np.zeros((3, 2))
        with self.assertRaises(InsufficientCoverage):
            fit_local_warp(lambda p: p, (90, 80), (90, 80), points, points,
                           points, points, 3., lambda: False)


if __name__ == '__main__':
    unittest.main()
