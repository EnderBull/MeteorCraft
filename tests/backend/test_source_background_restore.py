"""Exercise native source background restoration across the renderer stages."""

import copy
import unittest

import numpy as np

from meteor_align import photographic_mask, source_background
from meteor_align.local_projection import MercatorCanvas
from meteor_align.scaled_canvas import ScaledCanvas


class SourceBackgroundTests(unittest.TestCase):
    def test_detail_coordinates_keep_center_and_reject_clipped_ellipse(self):
        record = source_background.region_at(self.native, [0, 0, 1, 1], [256, 180], [.5, .5], 16, .6)
        bounds = record['region']
        np.testing.assert_allclose([(bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2],
                                   [127.5, 89.5], atol=1)
        self.assertEqual(record['strength'], .6)
        with self.assertRaisesRegex(ValueError, '画布边缘'):
            source_background.region_at(self.native, [0, 0, 1, 1], [256, 180], [0, .5], 16, .6)
        # Detail windows can extend past a canvas edge; a valid clicked
        # native center within such a window remains usable.
        source_background.region_at(self.native, [-.25, 0, .5, 1], [128, 180], [1, .5], 8, .6)

    def setUp(self):
        chart = MercatorCanvas([80., 20.], [-.13, -.12], .002, [64, 48], mirror_x=True)
        self.native = ScaledCanvas(chart, [256, 180])
        self.entry = dict(version=1, canvas=self.native.payload(), region=[24, 34, 232, 147], strength=1.)
        self.prob = np.ones((180, 256), np.float32)
        self.owners = np.zeros((180, 256), np.int16)
        self.owners[:, 128:] = 1
        self.matte = np.ones_like(self.prob)
        self.cover = np.ones_like(self.prob, bool)
        self.cover[:, 149:] = False
        self.ground = np.full((180, 256, 3), 14000., np.float32)

    def run_edit(self, winner, records=None, *, full=True, canvas=None):
        rgb = self.ground.copy()
        shots = source_background.capture_winners(winner, self.prob, self.owners, canvas or self.native,
                                                  records if records is not None else [self.entry], full=full)
        source_background.capture_base(rgb, shots)
        rgb += 3500.
        before = rgb.copy()
        result = source_background.apply(rgb, self.ground, self.matte, self.cover, shots)
        return before, rgb, result

    def test_continuous_across_owner_edges_and_keeps_existing_coverage(self):
        self.prob[105:116, 156:184] = .6
        self.owners[84:92, 166:183] = -1
        self.matte[93:103, 166:183] = .9
        ground_footprint = self.matte.copy()
        owners = self.owners.copy()
        chosen = self.ground + 8000
        chosen[:, 128:] += 500
        # The old dual-layer change is already in the output. Approach the
        # source reference without adding the prior correction again.
        before, after, report = self.run_edit(chosen)
        self.assertEqual(report['applied_regions'], 1)
        self.assertEqual(report['records'][0]['status'], 'applied')
        self.assertEqual(report['records'][0]['changed_pixels'], report['changed_pixels'])
        self.assertGreater(report['ground_only_pixels'], 100)
        self.assertTrue(21500. < after[90, 128, 1] < 22400.)
        self.assertLess(abs(float(after[90, 128, 1] - after[90, 127, 1])), 90)
        np.testing.assert_array_equal(after[self.prob < .95], before[self.prob < .95])
        np.testing.assert_array_equal(after[self.owners < 0], before[self.owners < 0])
        np.testing.assert_array_equal(after[self.matte < .995], before[self.matte < .995])
        np.testing.assert_array_equal(after[:34], before[:34])
        np.testing.assert_array_equal(self.matte, ground_footprint)
        np.testing.assert_array_equal(self.owners, owners)

    def test_skips_proxy_and_changed_native_geometry_with_reason(self):
        for full, canvas, reason in ((False, self.native, 'native_canvas_required'),
                                    (True, ScaledCanvas(self.native.base, [255, 180]), 'canvas_changed')):
            before, after, report = self.run_edit(self.ground + 4000, full=full, canvas=canvas)
            self.assertEqual(report['changed_pixels'], 0)
            self.assertEqual(report['records'][0]['status'], reason)
            self.assertEqual(len(report['skipped']), 1)
            np.testing.assert_array_equal(before, after)

    def test_native_trace_uses_only_bounded_input_copies(self):
        entry = {**self.entry, 'region': [95, 72, 146, 111]}
        snapshots = source_background.capture_winners(self.ground, self.prob, self.owners,
                                                       self.native, [entry], full=True)
        window = snapshots.windows[0]
        self.assertEqual(window.bounds, (39, 16, 202, 167))
        self.assertEqual(window.winner.shape[:2], (151, 163))
        self.ground[:, :, :] = 0
        self.assertTrue(np.all(window.winner == 14000))

    def test_reports_overlap_once_and_preserves_quantized_highlight(self):
        self.ground[89, 128] = 65000
        self.ground[90, 128] = 62000
        before, after, result = self.run_edit(self.ground + 9000, [self.entry, self.entry])
        actual = np.any(np.rint(after).clip(0, 65535) != np.rint(before).clip(0, 65535), axis=2)
        self.assertEqual(result['changed_pixels'], int(actual.sum()))
        self.assertEqual(after[89, 128, 0], before[89, 128, 0])
        self.assertLess(after[90, 128, 0], 65535.)

    def test_preserves_source_only_records_and_rejects_invalid_inputs(self):
        record = dict(version=1, inputs_digest='a'*64, source_background=[self.entry])
        self.assertEqual(photographic_mask.normalize(record), {**record, 'brushes': []})
        self.assertIsNone(photographic_mask.normalize({'version': 1, 'brushes': [], 'source_background': []}))
        with self.assertRaises(ValueError):
            source_background.normalize_records([self.entry]*3)
        for invalid in (dict(strength=True), dict(strength=float('nan')), dict(region=[-1, 34, 232, 147]),
                        dict(canvas={**self.native.payload(), 'extra': True})):
            with self.assertRaises(ValueError):
                source_background.normalize_records([{**self.entry, **invalid}])
        bad = copy.deepcopy(self.entry)
        bad['canvas']['base']['center_deg'] = None
        with self.assertRaises(ValueError):
            source_background.normalize_records([bad])
