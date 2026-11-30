"""Bound the extra wide-field reference attempt to independent overlap evidence."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from meteor_align.batch_solver import OVERLAP_FALLBACK_METHOD, run_batch_job
from meteor_align.project import signature


class WideOverlapFallbackTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.rows = [self.source(name) for name in ('target', 'first', 'second', 'low', 'high', 'unverified')]
        for item in self.rows[1:-1]:
            item['astrometry'] = self.model(item['path'])
        # Already accepted geometry is required. The same physical input is never its own reference.
        high = self.rows.pop(4)
        self.rows[-1]['astrometry'] = dict(image_signature=signature(self.rows[-1]['path']))
        alias = self.root / 'alias.tif'
        alias.hardlink_to(self.rows[0]['path'])
        self.rows.append(dict(id='alias', path=str(alias), content_role='sky', astrometry=self.model(str(alias))))
        self.rows.append(high)
        self.calls = []
        self.matches = []
        self.fail_ranked = False
        self.cancel_on_score = None
        self.reject_scored_references = False
        self.cancelled = False
        self.project = dict(sources=self.rows)

    def source(self, name):
        path = self.root / (name + '.tif')
        tifffile.imwrite(path, np.zeros((40, 40, 3), np.uint16), photometric='rgb')
        return dict(id=name, path=str(path), content_role='sky')

    def model(self, path):
        return dict(image_signature=signature(path), validation=dict(p95_px=1., max_px=3., heldout=20),
                    origin=path + '-model.json', payload={})

    def run_batch(self, name, wide=True):
        suite = self
        out = self.root / name

        class Solver:
            wide_association_version = ('wide-test-detection', 'wide-test-association') if wide else None

            def __init__(self, settings, *_):
                self.settings = settings

            def state_from_model(self, *_args, **_kwargs):
                return object()

            def solve(self, path, _output, **kwargs):
                reference = kwargs.get('reference_path')
                kind = Path(reference).stem if reference else 'blind'
                suite.calls.append(kind)
                if kind != 'high' or suite.fail_ranked:
                    raise ValueError('保留星未通过：synthetic')
                # The decision must already be durable before inspecting heldout stars.
                record = json.loads((out / 'solve-result.json').read_text(encoding='utf-8'))
                decision = record['overlap_fallback']['target']
                suite.assertEqual([(r['reference'], r['inliers']) for r in decision['candidates']],
                                  [('high', 105), ('low', 80)])
                suite.assertEqual(decision['selected'], 'high')
                return suite.model(path), None

        def match_seed(_source, reference, **_kwargs):
            candidate = Path(reference).stem
            self.matches.append(candidate)
            if candidate == self.cancel_on_score:
                self.cancelled = True
            if self.reject_scored_references and candidate in ('low', 'high'):
                raise ValueError('no viable overlap')
            return np.eye(3), dict(inliers={'first': 40, 'second': 45, 'low': 80, 'high': 105}[candidate])

        dates = {'target': 0, 'first': 1, 'second': 2, 'low': 3, 'high': 4, 'unverified': 9, 'alias': 10}
        def metadata(path):
            return dict(time_seconds=dates[Path(path).stem], capture_time='2025:01:01 00:00:00')

        with patch('meteor_align.seed_match.match_seed', side_effect=match_seed), \
             patch('meteor_align.sequence_seed.hypotheses', return_value=[]), \
             patch('meteor_align.batch_solver.frame_metadata', side_effect=metadata):
            return run_batch_job(self.project, dict(reuse_existing=True), out, lambda *_: None, lambda _: None,
                                 lambda: self.cancelled, Solver)

    def test_highest_overlap_is_committed_before_one_catalogue_attempt(self):
        report = self.run_batch('ranked')
        self.assertEqual(report['status'], 'completed')
        self.assertEqual(report['overlap_fallback']['target']['selected'], 'high')
        self.assertEqual([a['method'] for a in report['attempts']].count(OVERLAP_FALLBACK_METHOD), 1)

    def test_failure_cache_does_not_try_second_place_on_repeat(self):
        self.fail_ranked = True
        first = self.run_batch('first')
        self.assertEqual(first['status'], 'completed_with_failures')
        self.assertEqual(first['overlap_fallback']['target']['selected'], 'high')
        self.calls.clear()
        second = self.run_batch('same')
        self.assertEqual(second['overlap_fallback']['target']['selected'], 'high')
        self.assertEqual(self.calls, [])

    def test_stops_before_ranked_catalogue_when_cancelled_during_scoring(self):
        self.cancel_on_score = 'low'
        report = self.run_batch('cancelled')
        self.assertEqual(report['status'], 'cancelled')
        self.assertNotIn('high', self.calls)

    def test_cancellation_after_last_unusable_reference(self):
        self.cancel_on_score = 'high'
        self.reject_scored_references = True
        report = self.run_batch('cancelled-last')
        self.assertEqual(report['status'], 'cancelled')
        self.assertNotIn('overlap_fallback', report)
        self.assertNotIn('high', self.calls)

    def test_ordinary_solver_keeps_original_route(self):
        report = self.run_batch('ordinary', wide=False)
        self.assertEqual(report['status'], 'completed_with_failures')
        self.assertNotIn('overlap_fallback', report)
        self.assertNotIn('high', self.calls)


if __name__ == '__main__':
    unittest.main()

