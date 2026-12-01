"""Verify that packaged projects retain external source locations."""
import unittest
from pathlib import Path

from tests.frontend.package_fixture import read_project
import test_preparation_session


class FullFlowStateTest(unittest.TestCase):
    setUp = test_preparation_session.PreparationSessionTest.setUp
    _photo = test_preparation_session.PreparationSessionTest._photo
    _open = test_preparation_session.PreparationSessionTest._open

    def test_relative_original_path_resolves_and_round_trips_absolute(self):
        source = self._photo("relative", content_role="sky", original_path="relative.tif")
        self._open(source)
        loaded = self.session.project["sources"][0]
        self.assertEqual(Path(loaded["original_path"]), self.directory / "relative.tif")
        self.assertTrue(Path(loaded["original_path"]).is_file())
        self.session.set_last_page("panorama")
        self.session.save()
        raw = read_project(self.path)
        self.assertEqual(raw["sources"][0]["original_path"], str(self.directory / "relative.tif"))
        self.session.close()
        self.session.open(self.path)
        self.assertEqual(Path(self.session.project["sources"][0]["original_path"]), self.directory / "relative.tif")

if __name__ == "__main__":
    unittest.main()
