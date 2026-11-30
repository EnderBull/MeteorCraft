"""Guard the single same-lens physical prediction candidate and its historic fallback cache."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from meteor_align.batch_solver import PROFILE_FALLBACK_METHOD, run_batch_job
from meteor_align.catalog_solver import CatalogSolveFailure, CatalogSolver, _physical_wide_prediction
from meteor_align.project import signature
from meteor_align.wide_profile import WideProfilePrior, training_footprint


class WideProfileFallbackTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        names = ('target', 'nearest', 'second', 'narrow', 'prior', 'wrong-group', 'wrong-optics')
        self.items = []
        self.models = {}
        self.optics = {}
        self.calls = []
        self.cancelled = False
        self.cancel_during_scoring = False
        self.fail = False
        self.times = {name: i for i, name in enumerate(names)}
        for name in names:
            path = self.root/(name+'.tif')
            tifffile.imwrite(path, np.zeros((100, 100, 3), np.uint16), photometric='rgb')
            role = 'mixed' if name in ('nearest', 'second') else 'sky'
            item = dict(id=name, path=str(path), group_id='another' if name == 'wrong-group' else 'session',
                        content_role=role)
            self.items.append(item)
            self.optics[name] = ('different' if name == 'wrong-optics' else 'same', (), None)
            width = {'narrow': 65, 'prior': 80}.get(name, 90)
            self.models[name] = self.make_record(path, width, 1.0 if name == 'narrow' else .2)
            if name != 'target':
                item['astrometry'] = self.models[name]
        self.project = dict(sources=self.items)

    @staticmethod
    def make_record(path, width, reported_area):
        pairs = [dict(hip=4*i+1, heldout=False, pixel=[x, y])
                 for i, (x, y) in enumerate((x, y) for x in np.linspace(10, width, 6).tolist()
                                            for y in np.linspace(10, 90, 6).tolist())]
        pairs += [dict(hip=4*i+4, heldout=True, pixel=[x, y])
                  for i, (x, y) in enumerate(((0, 0), (0, 99), (99, 0), (99, 99)))]
        payload = dict(fit_metadata=dict(solver='wide_catalog_v1'), fit_pairs=pairs)
        return dict(image_signature=signature(path), origin=str(path)+'.json', payload=payload,
                    validation=dict(p95_px=1.1, max_px=3., heldout=20, fit=36,
                                    coverage_fraction=reported_area, edge_expected_quadrants=[0, 1, 2, 3],
                                    edge_holdout_quadrants=[3, 3, 3, 3]))

    def run_batch(self, folder, wide=True):
        suite = self
        out = self.root/folder

        class Solver:
            wide_association_version = ('wide-test-detection', 'wide-test-association') if wide else None

            def __init__(self, settings, *_):
                self.settings = settings

            def state_from_model(self, *_args, **_kwargs):
                return object()

            def solve(self, path, _output, **kwargs):
                profile = kwargs.get('profile_prediction_source')
                reference = kwargs.get('reference_path')
                self_kind = Path(reference).stem if reference else None
                suite.calls.append((self_kind, Path(profile.path).stem if profile else None))
                if profile is not None and suite.fail:
                    raise CatalogSolveFailure('保留星未通过', 'holdout_accuracy', 'edge_holdout_coverage')
                if profile is None:
                    raise ValueError('保留星未通过')
                decision = json.loads((out/'solve-result.json').read_text(encoding='utf-8'))
                suite.assertEqual(decision['profile_fallback']['target']['selected'], 'prior')
                suite.assertEqual(decision['profile_fallback']['target']['reference'], 'nearest')
                return suite.models[Path(path).stem], None

        def metadata(path):
            return dict(time_seconds=self.times[Path(path).stem], capture_time='2025:01:01 00:00:00')

        def optical_identity(path, _metadata):
            if Path(path).stem == 'wrong-optics' and self.cancel_during_scoring:
                self.cancelled = True
            return self.optics[Path(path).stem]

        bound = SimpleNamespace(image_width_px=100, image_height_px=100,
                                camera_calibration_profile=SimpleNamespace(base_projection_type='rectilinear'))
        with patch('meteor_align.seed_match.match_seed', return_value=(np.eye(3), dict(inliers=105))), \
             patch('meteor_align.sequence_seed.hypotheses', return_value=[]), \
             patch('meteor_align.terrain_seed.terrain_states', return_value={}), \
             patch('meteor_align.batch_solver.frame_metadata', side_effect=metadata), \
             patch('meteor_align.wide_profile.optical_identity', side_effect=optical_identity), \
             patch('meteor_align.wide_profile.bound_model', return_value=bound):
            return run_batch_job(self.project, dict(reuse_existing=True), out, lambda *_: None,
                                 lambda _: None, lambda: self.cancelled, Solver)

    def test_physical_forecast_keeps_both_measured_camera_handednesses(self):
        def to_rays(pixels):
            rays = np.column_stack((pixels / 1000, np.ones(len(pixels))))
            return rays / np.linalg.norm(rays, axis=1, keepdims=True)

        def to_pixels(rays):
            return rays[:, :2] * 1000 / rays[:, 2, None]

        profile = SimpleNamespace(scale_x_px=1000, pixel_to_camera_ray_points=to_rays,
                                  camera_ray_to_pixel_points=to_pixels)
        world = to_rays(np.array([[40, 25], [105, -320], [270, 70], [-41, -63], [335, 84]]))
        ids = np.array([0, 1, 2, 3])
        for hand in (-1, 1):
            camera = world @ np.diag([hand, 1, 1])
            expected = to_pixels(camera)
            forecast = _physical_wide_prediction(profile, hand, world, ids, expected[ids])
            np.testing.assert_allclose(forecast, expected, rtol=0, atol=1e-10)

    def test_changed_pose_reference_rejected_before_reading_frame(self):
        item = self.items[0]
        prior = WideProfilePrior('prior', self.items[4]['path'], self.models['prior'],
                               signature(item['path']), ['outdated'])
        solver = CatalogSolver.__new__(CatalogSolver)
        solver.cancelled = lambda: False
        with patch('meteor_align.catalog_solver.read_image') as reader:
            with self.assertRaisesRegex(ValueError, '源图像已变化'):
                solver.solve(item['path'], self.root/'model', reference_path=self.items[1]['path'],
                             profile_prediction_source=prior)
            reader.assert_not_called()

    def test_whole_sky_training_alone_controls_footprint(self):
        item = self.items[4]
        bound = SimpleNamespace(image_width_px=100, image_height_px=100,
                                camera_calibration_profile=SimpleNamespace(base_projection_type='rectilinear'))
        with patch('meteor_align.wide_profile.bound_model', return_value=bound):
            self.assertAlmostEqual(training_footprint(item, item['astrometry']), .56)
            item['astrometry']['validation']['edge_expected_quadrants'] = [0, 1, 2]
            self.assertIsNone(training_footprint(item, item['astrometry']))
            item['astrometry']['validation']['edge_expected_quadrants'].append(3)
            item['astrometry']['payload']['fit_pairs'][0]['hip'] = 4
            self.assertIsNone(training_footprint(item, item['astrometry']))

    def test_one_prior_is_selected_before_solving_and_keeps_old_order(self):
        report = self.run_batch('one')
        self.assertEqual(report['status'], 'completed', report)
        self.assertEqual([r['method'] for r in report['attempts']][-1], PROFILE_FALLBACK_METHOD)
        candidates = report['profile_fallback']['target']['candidates']
        self.assertEqual([r['id'] for r in candidates], ['prior', 'narrow'])
        self.assertEqual([row for row in self.calls if row[1]], [('nearest', 'prior')])

    def test_failed_prior_cache_is_independent_and_never_selects_second(self):
        self.fail = True
        report = self.run_batch('first')
        self.assertEqual(report['status'], 'completed_with_failures', report)
        expected_flags = ['holdout_accuracy', 'edge_holdout_coverage']
        self.assertEqual(report['attempts'][-1]['failure_flags'], expected_flags)
        journal = next(row for row in self.project['auto_attempts_v2'].values()
                       if row['method'] == PROFILE_FALLBACK_METHOD)
        self.assertEqual(journal['failure_flags'], expected_flags)
        self.calls.clear()
        report = self.run_batch('second')
        self.assertEqual(report['profile_fallback']['target']['selected'], 'prior')
        self.assertEqual(self.calls, [])
        self.models['prior']['payload']['fit_metadata']['calibration_revision'] = 2
        report = self.run_batch('profile-changed')
        self.assertEqual(self.calls, [('nearest', 'prior')])
        self.assertEqual([r['method'] for r in report['attempts']], [PROFILE_FALLBACK_METHOD])

    def test_cancellation_during_profile_scoring_never_starts_catalogue(self):
        self.cancel_during_scoring = True
        report = self.run_batch('cancel')
        self.assertEqual(report['status'], 'cancelled', report)
        self.assertNotIn('profile_fallback', report)
        self.assertFalse(any(profile for _, profile in self.calls))

    def test_ordinary_frames_keep_their_existing_path(self):
        report = self.run_batch('ordinary', wide=False)
        self.assertEqual(report['status'], 'completed_with_failures', report)
        self.assertNotIn('profile_fallback', report)
        self.assertFalse(any(profile for _, profile in self.calls))


if __name__ == '__main__':
    unittest.main()
