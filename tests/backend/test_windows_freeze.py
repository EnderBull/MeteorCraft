"""Check that the Windows freeze preserves the imagecodecs wheel layout."""

from pathlib import Path
import runpy
import unittest


class WindowsFreezeTests(unittest.TestCase):
    def test_imagecodecs_runtime_files_survive_filter(self):
        root = Path(__file__).resolve().parents[2]
        freeze = runpy.run_path(str(root / "packaging/windows/freeze.py"))
        wanted = freeze["wanted_dependency"]
        for relative in (
            "imagecodecs/__init__.py",
            "imagecodecs/_shared.cp310-win_amd64.pyd",
            "imagecodecs/_imcd.cp310-win_amd64.pyd",
            "imagecodecs/_cms.cp310-win_amd64.pyd",
            "imagecodecs/codec.dll",
            "imagecodecs.libs/codec.dll",
            "imagecodecs.libs/.load-order-imagecodecs",
        ):
            with self.subTest(relative=relative):
                self.assertTrue(wanted(Path(relative)))
        self.assertFalse(wanted(Path("../../Scripts/imagecodecs.exe")))
