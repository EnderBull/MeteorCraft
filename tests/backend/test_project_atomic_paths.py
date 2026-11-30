"""Regression coverage for atomic JSON publication on long Windows paths."""
import json
import os
from pathlib import Path
import tempfile
import unittest

from meteor_align.project import _json_io_path, save_project


class AtomicProjectPaths(unittest.TestCase):
    def test_failed_serialization_keeps_old_destination_and_discards_staging(self):
        with tempfile.TemporaryDirectory() as work:
            output = Path(work) / "工程.json"
            save_project(output, {"value": 42})
            with self.assertRaises(ValueError):
                save_project(output, {"value": float("nan")})
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), {"value": 42})
            self.assertEqual(list(output.parent.iterdir()), [output])

    @unittest.skipUnless(os.name == "nt", "Win32 UNC pathname syntax")
    def test_windows_network_and_existing_device_prefixes_are_preserved(self):
        network = os.sep * 2
        extended = network + "?" + os.sep
        share = os.sep.join(("example", "share", "a" * 230, "b" * 35, "file.json"))
        self.assertEqual(_json_io_path(Path(network + share)), Path(extended + "UNC" + os.sep + share))
        device = Path(network + "." + os.sep + "volume")
        self.assertEqual(_json_io_path(device), device)
        prefixed = Path(extended + "UNC" + os.sep + share)
        self.assertEqual(_json_io_path(prefixed), prefixed)

    @unittest.skipUnless(os.name == "nt", "Win32 pathname limit")
    def test_near_limit_and_extended_windows_targets_are_published_atomically(self):
        with tempfile.TemporaryDirectory() as work:
            # Match the preview cache failure: the final path was usable
            # while adding the old generated suffix crossed the Win32 limit.
            cache = Path(work) / ("a" * max(1, 210 - len(work)))
            cache.mkdir()
            performance = cache / "performance.json"
            length = len(str(performance))
            self.assertLess(length, 260)
            self.assertGreaterEqual(length + len("." + "a" * 32 + ".tmp"), 260)
            save_project(performance, {"phase": "预览"})
            self.assertEqual(json.loads(performance.read_text(encoding="utf-8")), {"phase": "预览"})

            deep = cache / ("数据" * 37 + ".json")
            self.assertGreaterEqual(len(str(deep)), 260)
            extended = Path(os.sep * 2 + "?" + os.sep + str(deep))
            try:
                save_project(deep, {"progress": 1})
                save_project(deep, {"progress": 2})
                self.assertEqual(json.loads(extended.read_text(encoding="utf-8")), {"progress": 2})
            finally:
                extended.unlink(missing_ok=True)
            self.assertEqual(list(cache.iterdir()), [performance])


if __name__ == "__main__":
    unittest.main()
