"""Initial lens hypotheses for stellar alignment against a stitched reference."""
from io import BytesIO
import math
import unittest

import numpy as np
import tifffile

from meteor_align.stitch_stars import _camera_trials, _equivalent_mm


class ExifTags(dict):
    valueof = dict.get


class StitchStarSeedTests(unittest.TestCase):
    def test_equivalent_focal_length_is_continuous_and_orientation_independent(self):
        for equivalent in (16, 18, 24, 26, 17.5):
            with self.subTest(equivalent=equivalent):
                tags = ExifTags({34665: {'FocalLength': (8, 1),
                                         'FocalLengthIn35mmFilm': equivalent}})
                focal = _equivalent_mm(tags)
                for w, h in ((6000, 4000), (4000, 6000)):
                    trials = _camera_trials(w, h, False, focal)
                    self.assertEqual(trials[0][0], 'rectilinear')
                    self.assertAlmostEqual(trials[0][1], 6000 * equivalent / 36)
                    self.assertIn('equidistant', [kind for kind, _ in trials])

    def test_tiff_top_level_fractional_equivalent(self):
        stream = BytesIO()
        tifffile.imwrite(stream, np.zeros((8, 8), np.uint8),
                         extratags=[(41989, '2I', 1, (35, 2), False)])
        stream.seek(0)
        with tifffile.TiffFile(stream) as tif:
            self.assertEqual(_equivalent_mm(tif.pages[0].tags), 17.5)

    def test_missing_bad_or_unsuitable_metadata_keeps_original_search(self):
        for square in (False, True):
            original = _camera_trials(6000, 4000, square, None)
            self.assertEqual(len(original), 5)
            self.assertEqual(original[0][0], 'equidistant' if square else 'rectilinear')
            for raw in (None, '', 'bad', (1, 0), -1, 0, math.inf, math.nan, 65000):
                with self.subTest(raw=raw, square=square):
                    tags = ExifTags({34665: {'FocalLength': (8, 1),
                                             'FocalLengthIn35mmFilm': raw}})
                    self.assertEqual(_camera_trials(6000, 4000, square, _equivalent_mm(tags)), original)

    def test_ultrawide_seed_comes_from_diagonal_and_preserves_rectilinear_fallback(self):
        for w, h in ((6000, 4000), (3000, 2000), (4000, 6000)):
            trials = _camera_trials(w, h, False, 8)
            self.assertEqual(trials[0][0], 'equidistant')
            self.assertAlmostEqual(trials[0][1], math.hypot(w, h) * .98 / math.pi)
            self.assertEqual(trials[1][0], 'rectilinear')
            self.assertAlmostEqual(trials[1][1], math.hypot(w, h) * 8 / math.hypot(36, 24))
            self.assertTrue(set(_camera_trials(w, h, False, None)).issubset(trials))
        trials = _camera_trials(6000, 4000, False, 14)
        self.assertEqual(sum(kind == 'rectilinear' and math.isclose(px, 6000*14/36)
                             for kind, px in trials), 1)
