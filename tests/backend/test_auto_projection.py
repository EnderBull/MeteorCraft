"""Automatic projection selection from a solved, uncropped footprint."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from meteor_align.auto_projection import select_projection
from meteor_align.local_projection import make_local_canvas, sample_boundaries
from meteor_align.review_geometry import canvas_for


class AutoProjectionTests(unittest.TestCase):
    def test_desktop_footprint_centers_the_covered_arc(self):
        from meteor_align.desktop_stitch import _coverage, _EQ_SIZE

        width, height = _EQ_SIZE
        for center in (0, 31, 179, -179):
            with self.subTest(center=center):
                arc = np.arange(-176., 177.) + center
                x = ((arc + 180) % 360) * width / 360 - .5
                native = Mock()
                native.transform.return_value = np.column_stack((x, np.full_like(x, height / 2 - .5)))
                span, _, yaw, _ = _coverage(native, None, None)
                self.assertAlmostEqual(span, 352)
                self.assertAlmostEqual(yaw, center)

    def test_coverage_selects_native_hugin_charts(self):
        cases = [
            (55, 40, 'rectilinear', 0),
            (170, 55, 'cylindrical', 1),
            (42, 142, 'vertical_mercator', 6),
            (128, 104, 'stereographic', 4),
            (270, 126, 'equirectangular', 2),
            (360, 55, 'cylindrical', 1),
        ]
        for horizontal, vertical, name, number in cases:
            with self.subTest(horizontal=horizontal, vertical=vertical):
                chosen = select_projection(horizontal, vertical)
                self.assertEqual(chosen['projection'], name)
                self.assertEqual(chosen['hugin_projection'], number)
                self.assertEqual(chosen['requested'], 'auto')
                self.assertTrue(chosen['reason'])

    def test_override_and_surround_defaults(self):
        self.assertEqual(select_projection(360, 180, full_sphere=True)['projection'], 'surround')
        selected = select_projection(360, 180, full_sphere=True, override='equirectangular')
        self.assertEqual(selected['projection'], 'equirectangular')
        self.assertEqual(selected['hugin_projection'], 2)
        self.assertEqual(select_projection(55, 20, override='panini')['hugin_projection'], 16)
        with self.assertRaises(ValueError):
            select_projection(55, 20, override='cubemap')

    def test_invalid_coverage_cannot_select_a_chart(self):
        for horizontal, vertical in ((-1, 30), (361, 45), (40, 181), (float('nan'), 40), (True, 42)):
            with self.subTest(horizontal=horizontal, vertical=vertical):
                with self.assertRaises(ValueError):
                    select_projection(horizontal, vertical)

    def test_local_default_uses_uncropped_wrap_safe_footprint(self):
        recipe = {'mode': 'local'}
        project = {}
        report = {'canvas': {'center_deg': [0, 0]},
                  'ground': {'poses': {}, 'anchor_id': 'known'},
                  }
        report['ground']['reference_pose'] = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
        lon, lat = np.meshgrid([334, 350, 0, 12, 26], [-22, 0, 22])
        sky = np.c_[lon.ravel(), lat.ravel()]
        default, settings = make_local_canvas(recipe, project, report, width=700, boundary_sky=sky)
        self.assertEqual(settings['projection'], 'rectilinear')
        self.assertAlmostEqual(settings['projection_decision']['horizontal_deg'], 52)
        self.assertAlmostEqual(settings['projection_decision']['vertical_deg'], 44)
        q = default.sky_to_pixel_points(sky)
        self.assertTrue(np.isfinite(q).all())
        self.assertTrue((q >= 0).all() and (q < np.asarray(default.size)).all())
        _, tilted = make_local_canvas(recipe, project, report, roll_deg=8, pitch_deg=2,
                                      width=700, boundary_sky=sky)
        self.assertEqual(tilted['projection_decision'], settings['projection_decision'])
        manual, _ = make_local_canvas(recipe, project, report, 'mercator', width=700, boundary_sky=sky)
        self.assertEqual(manual.payload()['projection'], 'mercator')
        with patch('meteor_align.local_projection.sample_boundaries', return_value=sky):
            checked = canvas_for((recipe, project, report), {})
        self.assertEqual(checked.base.payload()['projection'], 'rectilinear')

    def test_relative_portrait_preserves_frame_and_uses_long_edge(self):
        frame = 'relative_panorama_v1:' + 'a' * 64
        recipe = {'mode': 'local', 'coordinate_frame': frame}
        ground = dict(coordinate_frame=frame, anchor_id='known', poses={},
                      reference_pose=[[0, 1, 0], [0, 0, 1], [1, 0, 0]])
        report = {'canvas': {'center_deg': [0, 0]}, 'ground': ground}
        lon, lat = np.meshgrid([353, 0, 7], [-68, 0, 68])
        sky = np.c_[lon.ravel(), lat.ravel()]
        canvas, settings = make_local_canvas(recipe, {}, report, width=700, boundary_sky=sky)
        self.assertEqual(canvas.coordinate_frame, frame)
        self.assertEqual(settings['projection'], 'vertical_mercator')
        self.assertEqual(canvas.size[1], 700)
        self.assertLess(canvas.size[0], canvas.size[1])
        q = canvas.sky_to_pixel_points(sky)
        self.assertTrue(np.isfinite(q).all())
        self.assertTrue((q >= 0).all() and (q < np.asarray(canvas.size)).all())

    def test_boundary_reads_relative_camera_and_ignores_disabled_sources(self):
        frame = 'relative_panorama_v1:' + 'a' * 64
        ground = dict(coordinate_frame=frame, poses={}, sky_poses={'sky': np.eye(3).tolist()},
                      source_size=(120, 80), intrinsics=[60, 59.5, 39.5])
        project = {'sources': [{'id': 'sky', 'content_role': 'sky'},
                               {'id': 'disabled', 'content_role': 'ground', 'enabled': False}]}
        samples = sample_boundaries(project, {'ground': ground})
        self.assertEqual(samples.shape, (25 * 19, 2))
        self.assertTrue(np.isfinite(samples).all())


if __name__ == '__main__':
    unittest.main()

