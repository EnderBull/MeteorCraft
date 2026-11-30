"""Regression coverage for manual trails linked to the stitched workflow."""
import unittest
from unittest.mock import patch

import numpy as np
from meteorcraft_ui.application.manual import stitched_candidates


class StitchedManualCandidatesTest(unittest.TestCase):
    def test_new_reapplied_modified_and_undone_manual_selection(self):
        auto = dict(id="candidate-1", decision="accepted", outline=[[1, 1], [3, 1], [3, 3]])
        original = [[5., 5.], [9., 5.], [8., 7.]]
        changed = [[7., 5.], [9., 5.], [8., 7.]]
        model = {"candidates": [auto]}
        with patch("meteor_align.stitch_meteor.forward", side_effect=lambda points, _: points + 1):
            rows = stitched_candidates(model, [original])
            self.assertEqual(rows[0], auto)
            self.assertEqual((rows[1]["id"], rows[1]["decision"]), ("manual:0", "pending"))
            np.testing.assert_array_equal(rows[1]["target"], np.asarray(original) + 1)
            rows[1]["decision"] = "accepted"
            model["candidates"] = rows
            self.assertEqual(stitched_candidates(model, [original]), rows)
            self.assertEqual(stitched_candidates(model, [changed])[1]["decision"], "pending")
            self.assertEqual(stitched_candidates(model, []), [auto])
