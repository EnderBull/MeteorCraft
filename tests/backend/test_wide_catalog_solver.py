import unittest
from unittest.mock import patch

import numpy as np

from meteor_align.blind_solver import _wide_windows
from meteor_align.centroids import processed_star_detections, processed_star_points
from meteor_align.catalog_solver import (
    CatalogSolver, _aperture_pairs, _gnomonic_basis, _holdout_failure, _project_wide_catalog,
    _wide_image_center, _wide_seed_clipping, basis, nominal_horizontal_fov, plane, validate_settings, vectors, wide_edge_support,
)


class WideCatalogSolverTest(unittest.TestCase):
    def test_true_14mm_full_frame_field_is_validated(self):
        settings = dict(ra_deg=0, dec_deg=0, focal_mm=14, sensor_width_mm=36,
                        search_radius_deg=0, date='2025-10-20')
        self.assertAlmostEqual(nominal_horizontal_fov(validate_settings(settings)), 104.25, places=2)
        with self.assertRaises(ValueError):
            validate_settings(dict(settings, sensor_width_mm=40))
        with self.assertRaises(ValueError):
            validate_settings(dict(settings, focal_mm=13))

    def test_rotated_crops_preserve_original_pixel_association(self):
        w, h = 6000, 4000
        stars = np.array([[x, y] for x in range(600, 5601, 400) for y in range(300, 3801, 300)])
        crops = _wide_windows(stars, (w, h), w * 14 / 36)
        self.assertTrue(crops)
        for coords, measured in crops:
            self.assertEqual(len(coords), len(measured))
            self.assertTrue((np.abs(coords) < np.tan(np.deg2rad(12))).all())
            self.assertTrue(set(map(tuple, measured)).issubset(set(map(tuple, stars))))
        # Recentring a valid crop does not require stars around the optical centre.
        north = np.array([[x, y] for x in range(600, 5601, 200) for y in range(350, 901, 150)])
        self.assertTrue(_wide_windows(north, (w, h), w * 14 / 36))

    def test_image_center_changes_tangent_domain_without_changing_the_seed(self):
        old_center = [0., 0.]
        actual_center = [105., 4.]
        width, height = 6000, 4000
        forward, east, north = basis(*actual_center)
        camera = np.array([[2350, 0, width/2], [0, -2350, height/2], [0, 0, 1.]])
        stars = np.array([[74., -5.], [81., 8.], [100., 1.], [132., 18.], [300., 4.]])
        # A reflection in the image convention and arbitrary homogeneous scale
        # cannot change the observed training rays' front side.
        for handedness in (-1., 1.):
            world_to_pixel = camera @ np.vstack((east * handedness, north, forward))
            seed = world_to_pixel @ np.linalg.inv(_gnomonic_basis(old_center))
            old = _project_wide_catalog(seed, plane(stars, old_center))
            self.assertTrue(np.isnan(old[2:4]).all())
            for scale in (-3., 2.):
                with self.subTest(scale=scale, handedness=handedness):
                    center, recentered = _wide_image_center(
                        old_center, scale * seed, (width, height), vectors(stars[:2]))
                    np.testing.assert_allclose(center, actual_center, atol=1e-12)
                    observed = _project_wide_catalog(recentered, plane(stars, center))
                    expected = vectors(stars[:4]) @ world_to_pixel.T
                    np.testing.assert_allclose(observed[:4], expected[:, :2] / expected[:, 2, None], atol=1e-9)
                    np.testing.assert_allclose(observed[:2], old[:2], atol=1e-9)
                    self.assertTrue(np.isnan(observed[-1]).all())

    def test_wide_seed_clipping_reports_required_domain(self):
        size = (6000, 4000)
        camera = np.array([[2350, 0, 3000], [0, -2350, 2000], [0, 0, 1.]])
        old_center = [0., 0.]
        target_center = [105., 4.]
        forward, east, north = basis(*target_center)
        seed = camera @ np.vstack((east, north, forward)) @ np.linalg.inv(_gnomonic_basis(old_center))
        actual = _wide_seed_clipping(old_center, seed, target_center, size, None, [0, 1, 2, 3])
        self.assertTrue(any(row['samples'] == row['outside'] for row in actual.values()))
        _, centered = _wide_image_center(old_center, seed, size, vectors([[74., -5.], [81., 8.]]))
        aligned = _wide_seed_clipping(target_center, centered, target_center, size, None, [0, 1, 2, 3])
        self.assertTrue(all(row['outside'] == 0 for row in aligned.values()))

    def test_wide_retry_rejects_changed_input_before_reading(self):
        solver = CatalogSolver.__new__(CatalogSolver)
        solver.cancelled = lambda: False
        with patch('meteor_align.catalog_solver.signature', return_value=['changed']), \
             patch('meteor_align.catalog_solver.read_image') as read:
            with self.assertRaisesRegex(ValueError, '输入改变'):
                solver.solve('test.tif', 'model', _wide_retry={'input_signature': ['original']})
            read.assert_not_called()

    def test_invalid_gnomonic_projection_remains_ineligible(self):
        seed = np.array([[1., 0., 0.], [0., 1., 0.], [1., 0., -1.]])
        points = np.array([[1., 2.], [2., 3.], [np.nan, 0.]])
        projected = _project_wide_catalog(seed, points)
        self.assertTrue(np.isnan(projected[[0, 2]]).all())
        np.testing.assert_array_equal(projected[1], [2., 3.])

    def test_central_only_heldouts_never_supply_edge_evidence(self):
        size = (6000, 4000)
        pixels = np.array([[2900, 1900], [3100, 2100]])
        self.assertEqual(wide_edge_support(pixels, size), ([0, 0, 0, 0], [0, 1, 2, 3]))
        sky = np.zeros((32, 32), np.uint8)
        sky[:10] = 1
        north = np.array([[150, 150], [5800, 150], [2900, 1900]])
        self.assertEqual(wide_edge_support(north, size, sky), ([1, 1, 0, 0], [0, 1]))

    def test_holdout_reports_precision_and_missing_edge_independently(self):
        metrics = dict(p95_px=3., max_px=8., edge_expected_quadrants=[0, 1, 2, 3],
                       edge_holdout_quadrants=[4, 4, 3, 1])
        errors = np.array([1., 8.])
        self.assertIsNone(_holdout_failure(metrics, errors))
        missing = dict(metrics, edge_holdout_quadrants=[4, 4, 4, 0])
        self.assertEqual(_holdout_failure(missing, errors).flags, ['edge_holdout_coverage'])
        inaccurate = dict(metrics, max_px=8.01)
        self.assertEqual(_holdout_failure(inaccurate, errors).flags, ['holdout_accuracy'])
        both = dict(missing, max_px=8.01)
        failure = _holdout_failure(both, errors)
        self.assertEqual(failure.flags, ['holdout_accuracy', 'edge_holdout_coverage'])
        self.assertIn('8.01', str(failure))

    def test_heldout_offset_survives_association_without_entering_fit(self):
        solver = CatalogSolver.__new__(CatalogSolver)
        solver.cancelled = lambda: False
        solver.sky_mask = None
        points = np.array([[x, y] for x in range(100, 501, 50) for y in range(100, 451, 50)], dtype=float)
        measured = points.copy()
        measured[0, 1] += 12
        solver.catalog = np.arange(len(points), dtype=float)[:, None]
        ids, pixels, matrix, heldout = solver._refine_catalog_matches(
            points, measured, np.eye(3), (600, 550), initial_radius=35, wide=True)
        observed = np.flatnonzero(ids==0)
        self.assertEqual(len(observed), 1)
        self.assertTrue(heldout[observed[0]])
        np.testing.assert_allclose(matrix, np.eye(3), atol=1e-10)
        self.assertEqual(float(np.linalg.norm(pixels[observed[0]] - points[0])), 12)

        ids, _, _, _ = solver._refine_catalog_matches(
            points, measured, np.eye(3), (600, 550), initial_radius=35, wide=True, orientation_detections=[0])
        self.assertNotIn(0, ids)
        self.assertEqual(solver.wide_association['orientation_training'], 1)

    def test_fixed_aperture_discloses_competing_peaks_and_catalog_ids(self):
        hypotheses = np.array([[0, 0], [100, 0], [130, 0], [200, 0], [300, 0]], dtype=float)
        detections = np.array([[3, 0], [115, 0], [192, 0], [207, 0]], dtype=float)
        visible = np.ones(5, dtype=bool)
        ids, candidates, ambiguous = _aperture_pairs(hypotheses, detections, visible, visible)
        np.testing.assert_array_equal(ids, [0, 1, 2, 3, 4])
        np.testing.assert_array_equal(candidates, [0, 1, 1, 2, -1])
        np.testing.assert_array_equal(ambiguous, [False, True, True, True, False])

    def test_unfit_detection_still_prevents_false_uniqueness(self):
        prediction = np.array([[50, 50]], dtype=float)
        sole_fit_point = np.array([[60, 50]], dtype=float)
        saturated = np.array([[49, 50]], dtype=float)
        visible = np.ones(1, dtype=bool)
        _, _, ambiguous = _aperture_pairs(prediction, sole_fit_point, visible, visible, saturated)
        self.assertEqual(ambiguous.tolist(), [True])

    def test_detection_cut_by_fit_cap_still_vetoes_alternate_point(self):
        rng = np.random.default_rng(41)
        yy, xx = np.indices((120, 120))
        green = 3000 + rng.normal(0, 12, xx.shape)
        green += 2500 * np.exp(-.5 * (((xx - 49) / 1.2)**2 + ((yy - 50) / 1.2)**2))
        green += 7000 * np.exp(-.5 * (((xx - 61) / 1.2)**2 + ((yy - 50) / 1.2)**2))
        image = np.repeat(green.astype(np.uint16)[..., None], 3, axis=2)

        fit, shape_rejected, cap_rejected = processed_star_detections(image, max_stars=1)
        np.testing.assert_allclose(fit, [[61, 50]], atol=.5)
        np.testing.assert_allclose(cap_rejected, [[49, 50]], atol=.5)
        self.assertEqual(shape_rejected.shape, (0, 2))
        np.testing.assert_array_equal(processed_star_points(image, max_stars=1), fit)
        visible = np.ones(1, dtype=bool)
        prediction = np.array([[49., 50.]])
        _, _, without_blocker = _aperture_pairs(prediction, fit, visible, visible)
        _, _, with_blocker = _aperture_pairs(prediction, fit, visible, visible, cap_competitors=cap_rejected)
        _, _, farther = _aperture_pairs(fit, fit, visible, visible, cap_competitors=cap_rejected)
        self.assertFalse(without_blocker[0])
        self.assertTrue(with_blocker[0])
        self.assertFalse(farther[0])

    def test_detected_elongated_component_vetoes_alternate_point(self):
        rng = np.random.default_rng(27)
        yy, xx = np.indices((120, 120))
        green = 3000 + rng.normal(0, 12, xx.shape)
        green += 7000 * np.exp(-.5 * (((xx - 45) / 5)**2 + ((yy - 60) / .9)**2))
        green += 5500 * np.exp(-.5 * (((xx - 58) / 1.2)**2 + ((yy - 54) / 1.2)**2))
        image = np.repeat(green.astype(np.uint16)[..., None], 3, axis=2)
        fit, unfit = processed_star_points(image, include_shape_rejected=True)
        self.assertLess(float(np.linalg.norm(unfit - [45, 60], axis=1).min()), 1.)
        self.assertLess(float(np.linalg.norm(fit - [58, 54], axis=1).min()), 1.)
        self.assertGreater(float(np.linalg.norm(fit - [45, 60], axis=1).min()), 5.)
        visible = np.ones(1, dtype=bool)
        prediction = np.array([[45., 60.]])
        _, _, ambiguous = _aperture_pairs(prediction, fit, visible, visible, unfit)
        self.assertEqual(ambiguous.tolist(), [True])
