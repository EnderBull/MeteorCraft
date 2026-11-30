import unittest

import numpy as np

from meteor_align.partitioned_panorama import _window
from scripts.diagnostics.viewport_detail.compact_blend import blend_window


class ViewportBlendTests(unittest.TestCase):
    def test_offset_layer_holes_and_missing_owner_match_full_window(self):
        rng = np.random.default_rng(271)
        height, width = 241, 835
        base = rng.integers(0, 65536, (height, width, 4), dtype=np.uint16)
        base[..., 3] = 65535
        base[:7, :, 3] = 0
        patch = base[17:154, 39:203].copy()
        patch[20:27, :, 3] = 0
        patch[..., :3] //= 2
        layers = [(11, 7, base), (50, 24, patch)]
        owners = np.zeros((height, width), np.int32)
        owners[24:145, 65:175] = 1
        owners[38:46, 120:140] = -1
        ref = _window(layers, owners.copy(), 11, 7, (0,), lambda: False)
        got = blend_window(layers, owners, 11, 7, lambda: False)
        np.testing.assert_array_equal(got, ref)
