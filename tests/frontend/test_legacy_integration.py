"""Check restored options and project lifecycle bindings at their actual entry points."""
import unittest
from copy import deepcopy

import test_preparation_session


class LegacyIntegrationTests(unittest.TestCase):
    setUp = test_preparation_session.PreparationSessionTest.setUp
    _open = test_preparation_session.PreparationSessionTest._open
    _photo = test_preparation_session.PreparationSessionTest._photo
    _model = test_preparation_session.PreparationSessionTest._model

    def test_failed_import_report_persists_and_template_does_not_change_source(self):
        self._open()
        report = self.session.apply_material_import({"items": [], "issues": [{"path": "bad.tif", "reason": "bad"}],
                                                    "cancelled": False}, "base", self.session.material_token)
        self.session.save()
        original = self.path.read_bytes()
        self.session.close()
        self.session.open(self.path)
        self.assertEqual(self.session.project["meteorcraft_ui"]["last_import_report"]["issues"], report["issues"])
        template = deepcopy(self.session.project)
        self.session.create("example copy", self.directory, template=template)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(self.session.project["name"], "example copy")
        self.assertNotEqual(template["name"], "example copy")
