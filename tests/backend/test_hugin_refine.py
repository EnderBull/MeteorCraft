from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from meteor_align.hugin_refine import control_points, refine


class HuginRefineTests(TestCase):
    def test_only_normal_correspondences_are_used(self):
        data = b"c n1 N2 x0 y3.4 X100.2 Y0 t0\nc n1 N1 x2 y3 X4 Y5 t1\n"
        self.assertEqual(control_points(data), [(1, 2, 0., 3.4, 100.2, 0.)])

    def test_optional_refinement_preserves_solution_and_propagates_cancel(self):
        with TemporaryDirectory() as directory:
            pto = Path(directory) / "alignment.pto"
            initial = b"c n0 N1 x30 y25 X40 Y60 t0\n"
            pto.write_bytes(initial)
            for error in [ValueError("projection failed"), InterruptedError("cancelled")]:
                with patch("meteor_align.hugin_refine.weak_pairs", side_effect=error):
                    if isinstance(error, InterruptedError):
                        with self.assertRaises(InterruptedError):
                            refine(pto, [], (6000, 4000), print, lambda: True)
                    else:
                        candidate, report = refine(pto, [], (6000, 4000), print, lambda: False)
                        self.assertIsNone(candidate)
                        self.assertEqual(report["retained_coarse"], str(error))
                    self.assertEqual(pto.read_bytes(), initial)
