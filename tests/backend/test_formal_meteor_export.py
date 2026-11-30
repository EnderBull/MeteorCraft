"""Exercise the real TIFF segment writer across candidate and strip boundaries."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import ImageCms
import tifffile

from meteor_align import formal_meteor_export as formal


class FormalMeteorWriterTests(unittest.TestCase):
    def test_overlapping_candidates_and_partial_last_strip(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            base = np.full((15, 32, 4), 12000, np.uint16)
            base[..., 3] = 65535
            base[0, 0] = 0
            icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
            tifffile.imwrite(root / "base.tif", base, photometric="rgb", extrasamples="unassalpha",
                             compression="lzw", rowsperstrip=4, iccprofile=icc)
            plan = formal.PairPlan(b"", (32, 15), {}, [], [], [])
            composite = base.copy()
            layer = np.zeros_like(base)

            def signals(plan, size, storage, profile, adobe, block, progress, cancelled):
                self.assertEqual(block, (4, 32))
                entries = {}
                for top, left in ((6, 8), (8, 10)):
                    signal = np.full((5, 6, 4), 0.02, np.float32)
                    signal[..., 0] = 0.35
                    entry = (top, left, signal.shape, storage.tell())
                    storage.write(signal.tobytes())
                    for strip in range(top // 4, (top + 4) // 4 + 1):
                        entries.setdefault((strip, 0), []).append(entry)
                    area = np.s_[top:top + 5, left:left + 6]
                    formal.blend_signal(base[area], composite[area], layer[area],
                                        signal[..., 0], signal[..., 1:], adobe)
                formal.straight_layer(base, composite, layer)
                return entries

            from meteor_align.export_progress import ExportProgress
            events = []
            tracker = ExportProgress(lambda done, total, message: events.append(done))
            with patch.object(formal, "_signals", signals):
                formal.write_pair(root / "base.tif", plan, {"percent": 100}, root, root,
                                  tracker, lambda: False, include_base=True)
            self.assertEqual(events, sorted(events))
            self.assertGreater(len(set(events)), 10)
            self.assertLess(max(events), 100)
            for filename, expected in (("流星合成图.tif", composite), ("流星透明层.tif", layer)):
                with tifffile.TiffFile(root / filename) as tif:
                    self.assertTrue(tif.is_bigtiff)
                    self.assertEqual(tif.pages[0].tags[34675].value, icc)
                    np.testing.assert_array_equal(tif.asarray(), expected)
