"""Bright-trail detection regressions with controlled ridge and star geometry."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from meteor_align import meteor_detect


class MeteorDetectionTests(unittest.TestCase):
    def setUp(self):
        noise = np.random.default_rng(3261).normal(0, 12, size=(240, 512))
        self.gray = np.uint16(np.rint(200 + noise))

    def detect(self, seed=None, probability=None):
        pixels = np.repeat(self.gray[..., None], 3, axis=2)
        with (
            patch.object(meteor_detect, 'read_pixels', return_value=pixels),
            patch.object(meteor_detect, 'signature', return_value=['scene.tif', 0, 0]),
            patch('meteor_align.sky_segment.segment_probability', return_value=probability),
        ):
            if seed is None:
                return meteor_detect.detect('scene.tif')
            with patch.object(cv2, 'HoughLinesP', return_value=np.asarray(seed).reshape(-1, 1, 4)):
                return meteor_detect.detect('scene.tif')

    def test_follows_faint_tail_without_linking_a_star(self):
        self.gray[99:102, 100:241] += 280
        self.gray[99:102, 241:276] += 24
        cv2.circle(self.gray, (285, 100), 4, 1600, -1)
        result = self.detect(seed=[100, 100, 240, 100])
        self.assertEqual(len(result['candidates']), 1)
        candidate = result['candidates'][0]
        self.assertGreaterEqual(candidate['end'][0], 270)
        self.assertLessEqual(candidate['end'][0], 277)
        self.assertEqual(candidate['status'], 'pending')
        self.assertEqual(result['semantic_classification'], 'unconfirmed')

    def test_dark_gap_immediately_after_the_seed_stops_before_a_star(self):
        self.gray.fill(200)
        self.gray[99:102, 100:241] += 280
        cv2.circle(self.gray, (250, 100), 4, 1600, -1)
        candidate, = self.detect(seed=[100, 100, 240, 100])['candidates']
        self.assertEqual(candidate['end'][0], 240)

    def test_collinear_stars_do_not_qualify_as_continuous_core(self):
        for x in range(100, 173, 8):
            cv2.circle(self.gray, (x, 100 + (x % 3) - 1), 2, 2100, -1)
        result = self.detect(seed=[100, 100, 172, 100])
        self.assertEqual(result['status'], 'no_candidates')

    def test_short_continuous_trail_is_kept_by_hough_detection(self):
        self.gray[100:102, 100:134] += 280
        result = self.detect()
        self.assertEqual(len(result['candidates']), 1)
        self.assertGreaterEqual(result['candidates'][0]['length'], 22)
        self.assertEqual(result['candidates'][0]['status'], 'pending')

    def test_tail_cannot_cross_sky_exclusion(self):
        self.gray[99:102, 100:241] += 280
        self.gray[99:102, 241:280] += 24
        probability = np.ones(self.gray.shape, dtype=np.float32)
        for excluded_x in (241, 256):
            with self.subTest(excluded_x=excluded_x):
                probability.fill(1.)
                probability[:, excluded_x] = 0
                result = self.detect(seed=[100, 100, 240, 100], probability=probability)
                self.assertEqual(len(result['candidates']), 1)
                self.assertLess(result['candidates'][0]['end'][0], excluded_x)

    def test_crossing_short_trails_remain_independent(self):
        y, x = np.mgrid[:240, :512]
        gray = np.random.default_rng(3261).normal(200, 6, size=y.shape)
        for start_y, end_y in ((100, 100), (97, 103)):
            dx, dy = 28, end_y - start_y
            distance = np.abs(dx * (y - start_y) - dy * (x - 100)) / np.hypot(dx, dy)
            gray += 310 * np.exp(-.5 * (distance / .9) ** 2) * ((x >= 100) & (x <= 128))
        self.gray = np.rint(gray).astype(np.uint16)
        candidates = self.detect()['candidates']
        self.assertEqual(len(candidates), 2)
        deltas = sorted(abs(c['end'][1] - c['start'][1]) for c in candidates)
        self.assertLessEqual(deltas[0], 1)
        self.assertGreaterEqual(deltas[1], 4)

    def curved_fixture(self, center_y=100):
        y, x = np.mgrid[:240, :512]
        gray = np.random.default_rng(3261).normal(200, 10, size=x.shape)
        ridge = center_y + .00032 * (x - 170) ** 2
        amplitude = np.where((x >= 90) & (x <= 250), 320, np.where((x > 250) & (x <= 363), 28, 0))
        gray += amplitude * np.exp(-.5 * ((y - ridge) / 1.35) ** 2)
        self.gray = np.rint(gray).astype(np.uint16)
        cv2.circle(self.gray, (376, center_y + 14), 4, 1800, -1)
        return [90, center_y + 2, 250, center_y + 2]

    def test_curved_weak_tail_stays_on_the_ridge_and_clear_of_nearby_star(self):
        seed = self.curved_fixture()
        candidate, = self.detect(seed=seed)['candidates']
        self.assertGreaterEqual(candidate['end'][0], 354)
        self.assertLessEqual(candidate['end'][0], 366)
        self.assertAlmostEqual(candidate['end'][1], 112, delta=2)
        polygon = np.asarray(candidate['polygon'])
        self.assertGreater(len(polygon), 4)
        self.assertLess(polygon[:, 0].max(), 372)
        self.assertEqual(candidate['status'], 'pending')

    def test_curved_selection_adds_side_room_without_moving_either_end(self):
        seed = self.curved_fixture()
        with patch.object(meteor_detect, '_CURVE_HALF_WIDTH_PX', 8.):
            original, = self.detect(seed=seed)['candidates']
        widened, = self.detect(seed=seed)['candidates']
        for field in ('start', 'end', 'length', 'support', 'reason'):
            self.assertEqual(widened[field], original[field])
        old, new = (np.asarray(candidate['polygon']) for candidate in (original, widened))
        side = len(old) // 2
        for cap in ([0, -1], [side - 1, side]):
            np.testing.assert_allclose(new[cap].mean(axis=0), old[cap].mean(axis=0))
        np.testing.assert_allclose((new[:side] + new[side:][::-1]) / 2,
                                   (old[:side] + old[side:][::-1]) / 2)
        np.testing.assert_allclose(np.linalg.norm(new - old, axis=1), 5.)

        # Keep room on unobstructed segments. The added mask, including the
        # default 20-pixel expansion, must avoid the excluded patch.
        probability = np.ones(self.gray.shape, dtype=np.float32)
        probability[67:69, 165:175] = 0
        safe, = self.detect(seed=seed, probability=probability)['candidates']
        for field in ('start', 'end', 'length', 'support', 'reason'):
            self.assertEqual(safe[field], original[field])
        safe_side_shift = np.linalg.norm(np.asarray(safe['polygon']) - old, axis=1)
        self.assertAlmostEqual(safe_side_shift.min(), 0.)
        self.assertAlmostEqual(safe_side_shift.max(), 5.)
        from meteor_align.core import selection_alpha
        height, width = self.gray.shape
        mask, _ = selection_alpha((width, height), [safe['polygon']], 12, 20)
        self.assertFalse(np.any(mask & (probability == 0)))

    def test_curved_band_stops_at_one_pixel_exclusion_and_clips_at_image_edge(self):
        seed = self.curved_fixture(center_y=2)
        probability = np.ones(self.gray.shape, dtype=np.float32)
        probability[:, 318] = 0
        candidate, = self.detect(seed=seed, probability=probability)['candidates']
        self.assertGreaterEqual(candidate['end'][0], 312)
        self.assertLess(candidate['end'][0], 318)
        polygon = np.asarray(candidate['polygon'], dtype=np.float32)
        self.assertTrue(np.all(polygon >= 0))
        self.assertEqual(polygon[:, 1].min(), 0)
        self.assertLess(polygon[:, 0].max(), 318)
        self.assertEqual(len(np.unique(polygon, axis=0)), len(polygon))
        self.assertGreater(cv2.contourArea(polygon), 1000)

    def test_reports_a_continuous_tail_at_the_tracking_limit(self):
        noise = np.random.default_rng(3261).normal(0, 12, size=(240, 640))
        self.gray = np.uint16(np.rint(200 + noise))
        self.gray[99:102, 90:241] += 280
        self.gray[99:102, 241:640] += 40
        candidate, = self.detect(seed=[90, 100, 240, 100])['candidates']
        self.assertGreater(candidate['end'][0], 450)
        self.assertLessEqual(candidate['end'][0], 541)
        self.assertIn('自动延伸达到上限', candidate['reason'])

    def test_long_seed_keeps_the_narrow_core_before_a_dark_tip(self):
        self.gray[99:101, 100:247] += 260
        cv2.circle(self.gray, (273, 100), 2, 1800, -1)
        with patch.object(meteor_detect, '_paired_edge_seeds', return_value=()):
            candidate, = self.detect(seed=[100, 100, 275, 100])['candidates']
        self.assertLess(candidate['start'][0], 105)
        self.assertGreater(candidate['end'][0], 240)
        self.assertLess(candidate['end'][0], 256)
        self.assertEqual(candidate['status'], 'pending')

    def test_adjoining_edges_require_a_narrow_ridge_in_allowed_sky(self):
        self.gray[99:101, 100:165] += 160
        edges = np.float32([[[100, 101, 127, 101]], [[131, 101, 163, 101]]])
        detector = unittest.mock.Mock()
        detector.detect.return_value = (edges, None, None, None)
        with (patch.object(cv2, 'createLineSegmentDetector', return_value=detector),
              patch.object(cv2, 'HoughLinesP', return_value=None)):
            candidate, = self.detect()['candidates']
            self.assertGreater(candidate['length'], 59)
            self.assertEqual(candidate['status'], 'pending')
            allowed = np.ones(self.gray.shape, dtype=np.float32)
            allowed[:, 129:131] = 0
            self.assertEqual(self.detect(probability=allowed)['candidates'], [])
            # A broad bright edge or two groups of blinking points can also
            # generate two collinear segments, without a shared narrow spine.
            self.gray[94:106, 100:165] = 700
            self.assertEqual(self.detect()['candidates'], [])
            self.gray[:] = 200
            for x in range(100, 165, 10):
                cv2.circle(self.gray, (x, 100), 2, 1800, -1)
            self.assertEqual(self.detect()['candidates'], [])

    def test_recovered_curved_ridge_is_deduplicated_when_fully_covered(self):
        y, x = np.mgrid[:250, :600]
        gray = np.random.default_rng(3261).normal(200, 6, size=x.shape)
        ridge = 100 + .0002 * (x - 270) ** 2
        gray += 310 * np.exp(-.5 * ((y - ridge) / .85) ** 2) * ((x >= 50) & (x <= 470))
        self.gray = np.rint(gray).astype(np.uint16)
        seeds = [[100, 106, 232, 100], [258, 100, 402, 103]]
        candidate, = self.detect(seed=seeds)['candidates']
        self.assertLess(candidate['start'][0], 55)
        self.assertGreater(candidate['end'][0], 463)

    def test_true_short_tracks_are_seeded_at_horizontal_and_diagonal_angles(self):
        y, x = np.mgrid[:240, :512]
        for run, rise in ((14, 0), (10, 10)):
            with self.subTest(run=run, rise=rise):
                distance = np.abs(run * (y - 100) - rise * (x - 100)) / np.hypot(run, rise)
                along = (run * (x - 100) + rise * (y - 100)) / np.hypot(run, rise)
                gray = np.random.default_rng(3261).normal(200, 6, size=x.shape)
                gray += 320 * np.exp(-.5 * (distance / .75) ** 2) * (
                    (along >= 0) & (along <= np.hypot(run, rise))
                )
                self.gray = np.rint(gray).astype(np.uint16)
                candidate, = self.detect()['candidates']
                self.assertLess(candidate['length'], 22)
                self.assertGreaterEqual(candidate['length'], 12)
                self.assertAlmostEqual(candidate['end'][1] - candidate['start'][1], rise, delta=2)

    def test_short_bright_track_can_be_wider_than_a_narrow_seed(self):
        y, x = np.mgrid[:240, :512]
        angle = np.deg2rad(70)
        distance = np.cos(angle) * (y - 100) - np.sin(angle) * (x - 100)
        along = np.cos(angle) * (x - 100) + np.sin(angle) * (y - 100)
        gate = np.clip(np.minimum(along + 2, 20 - along) / 3, 0, 1)
        background = np.random.default_rng(3261).normal(200, 6, size=x.shape)
        gray = background + 700 * np.exp(-.5 * (distance / 1.6) ** 2) * gate
        self.gray = np.rint(gray).astype(np.uint16)
        candidate, = self.detect()['candidates']
        self.assertGreater(candidate['length'], 18)
        self.assertLess(candidate['length'], 25)
        self.assertGreater(candidate['end'][1] - candidate['start'][1], 17)
        self.assertEqual(candidate['status'], 'pending')

    def test_aligned_gaussian_stars_cannot_seed_a_short_trail(self):
        y, x = np.mgrid[:240, :512]
        gray = np.random.default_rng(3261).normal(200, 6, size=x.shape)
        for i, x_star in enumerate(range(100, 144, 7)):
            y_star = 99 + i % 3
            distance_squared = (x - x_star) ** 2 + (y - y_star) ** 2
            gray += 1500 * np.exp(-.5 * distance_squared / 1.35 ** 2)
        self.gray = np.rint(gray).astype(np.uint16)
        self.assertEqual(self.detect()['candidates'], [])

    def test_a_narrow_continuous_trail_can_have_repeated_fades(self):
        y, x = np.mgrid[:240, :512]
        gray = np.random.default_rng(3261).normal(200, 6, size=x.shape)
        amplitude = np.where((x >= 100) & (x <= 144), 320., 0.)
        for left in (108, 119, 131):
            amplitude[(x >= left) & (x < left + 3)] = 50.
        gray += amplitude * np.exp(-.5 * ((y - 100) / .75) ** 2)
        self.gray = np.rint(gray).astype(np.uint16)
        self.assertTrue(any(candidate['length'] >= 40 for candidate in self.detect()['candidates']))

    def test_short_near_parallel_trail_independent_of_longer_trail(self):
        y, x = np.mgrid[:240, :512]
        gray = np.random.default_rng(3261).normal(200, 6, size=x.shape)
        for first, last, row in ((100, 230, 100), (215, 235, 103)):
            gray += 320 * np.exp(-.5 * ((y - row) / .6) ** 2) * ((x >= first) & (x <= last))
        self.gray = np.rint(gray).astype(np.uint16)
        proposals = self.detect()['candidates']
        self.assertTrue(any(candidate['length'] >= 125 for candidate in proposals))
        self.assertTrue(any(candidate['length'] < 25 and candidate['end'][1] > 102
                            for candidate in proposals))

    def test_repeated_curve_passes_stop_at_mask(self):
        noise = np.random.default_rng(3261).normal(0, 12, size=(240, 640))
        self.gray = np.uint16(np.rint(200 + noise))
        self.gray[99:102, 90:241] += 280
        self.gray[99:102, 241:640] += 40
        probability = np.ones(self.gray.shape, dtype=np.float32)
        probability[:, 510] = 0
        candidate, = self.detect(seed=[90, 100, 240, 100], probability=probability)['candidates']
        self.assertGreaterEqual(candidate['end'][0], 505)
        self.assertLess(candidate['end'][0], 510)
        self.assertLess(np.asarray(candidate['polygon'])[:, 0].max(), 510)

    def test_curved_overlap_does_not_drop_a_distinct_tail(self):
        first = np.asarray([[48, 111], [170, 102], [295, 100], [420, 106]], dtype=float)
        second = np.asarray([[170, 102], [295, 100], [420, 106], [470, 109]], dtype=float)
        self.assertFalse(meteor_detect._same_ridge(first, second))
        self.assertFalse(meteor_detect._same_ridge(second, first))

    def test_duplicates_are_measured_over_the_shared_extent(self):
        self.gray[99:102, 50:251] += 280
        # Extrapolating the short line to the end of the long one would miss.
        result = self.detect(seed=[[50, 100, 250, 100], [50, 100, 95, 101]])
        self.assertEqual(len(result['candidates']), 1)


if __name__ == '__main__':
    unittest.main()
