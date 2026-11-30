"""Test acceptance-tool invariants with small files and no real workloads."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import tifffile

from accept_real_flow import Acceptance, panorama_pixel_evidence, save_json, digest


class AcceptanceToolTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(dir=os.environ.get("METEOR_ACCEPTANCE_TEST_ROOT"))
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.driver = Acceptance.__new__(Acceptance)
        self.driver.args = SimpleNamespace(case=self.root / "case.json", phase="export-b", exclude_source=[])
        self.driver.calibration = {}
        self.driver.archives = {}

    def test_archived_region_is_bound_to_the_same_source(self):
        photo, project, origin = (self.root / name for name in ("photo.tif", "legacy.json", "model.json"))
        for path in (photo, project, origin):
            path.touch()
        signature = [str(photo), 0, 19]
        region = {"source_signature": signature, "polygon_px": [[0, 0], [10, 0], [10, 10]]}
        record = {"origin": origin.name, "payload": {"field": "tested"},
                  "image_signature": signature, "region_input": region}
        source = {"path": str(photo), "calibration_sky_region": region, "sky_edge_exclusion_required": True,
                  "astrometry": record, "last_catalog_solve": {"status": "failed"}}
        validate = Mock()
        inspect = Mock(return_value={"payload": record["payload"], "report": {"valid_samples": 30}})
        backend = SimpleNamespace(
            signature=lambda _: signature, load=Mock(return_value={"sources": [source]}),
            preparation=SimpleNamespace(_check_model=validate, astrometry=SimpleNamespace(inspect_model=inspect)),
        )
        self.driver.backend = backend
        row = {"calibration": project.name, "role": "sky"}
        fields, evidence = self.driver.archived_source(photo, row)
        self.assertEqual(fields["calibration_sky_region"], region)
        self.assertTrue(fields["sky_edge_exclusion_required"])
        self.assertEqual(fields["astrometry"]["image_signature"], signature)
        self.assertEqual(fields["astrometry"]["origin"], str(origin))
        self.assertEqual(record["origin"], origin.name)
        self.assertEqual(evidence["status"], "archived")
        validate.assert_called_once_with({"path": str(photo), "content_role": "sky",
                                         "calibration_sky_region": region, "sky_edge_exclusion_required": True},
                                        fields["astrometry"])
        fresh, evidence = self.driver.archived_source(photo, {**row, "role": "mixed", "solve": True})
        self.assertEqual(fresh, {key: value for key, value in fields.items() if key != "astrometry"})
        self.assertEqual(evidence["status"], "pending")
        ground, evidence = self.driver.archived_source(photo, {**row, "role": "ground"})
        self.assertEqual(ground, {})
        self.assertEqual(evidence["status"], "not_applicable")
        backend.load.assert_called_once()
        inspect.assert_called_once()
        backend.signature = lambda _: [str(photo), 10, 19]
        with self.assertRaisesRegex(ValueError, "region signature mismatch"):
            self.driver.archived_source(photo, row)

    def test_stage_selection_preserves_ground_rows(self):
        roles = ("sky", "mixed", "ground")
        sources = [{"id": role, "path": str(self.root / (role + ".tif")), "content_role": role,
                    "usage": "base", "base_enabled": True} for role in roles]
        project = {"sources": sources}
        self.driver.backend = SimpleNamespace(belongs=lambda row, purpose: row["usage"] == purpose,
                                              enabled=lambda row, purpose: row.get(f"{purpose}_enabled", False))
        self.driver.stage = "mixed"
        self.driver.stage_spec = {"roles": ["sky", "mixed"]}
        self.driver.path_materials = {Path(row["path"]): {"role": row["content_role"]} for row in sources}
        self.driver.args.exclude_source = ["mixed"]

        def enable(key, purpose, value):
            self.assertEqual(purpose, "base")
            next(row for row in sources if row["id"] == key)["base_enabled"] = value

        self.driver.session = SimpleNamespace(project=project, set_material_enabled=Mock(side_effect=enable))
        self.driver.controller = SimpleNamespace(_refresh=Mock())
        self.driver.inventory = lambda: [{**row, "role": row["content_role"]} for row in sources]
        result = self.driver.selection()
        self.assertEqual(result["base_participants"], ["sky"])
        self.assertEqual([row["id"] for row in result["excluded"]], ["mixed"])
        self.assertEqual(len(sources), 3)
        self.driver.selection_evidence = self.root
        save_json(self.root / "select.json", {"status": "completed", "result": result})
        self.driver.check_selection()
        sources[2]["base_enabled"] = True
        with self.assertRaisesRegex(ValueError, "no longer matches"):
            self.driver.check_selection()

    def test_tiff_stripes_and_historical_delivery_protection(self):
        self.driver.evidence = self.root / "evidence"
        stage = self.driver.evidence / "stages" / "full"
        stage.mkdir(parents=True)
        self.driver.delivery = self.root / "delivery"
        self.driver.delivery.mkdir()
        self.driver.protection = self.driver.evidence / "protected.json"
        save_json(self.driver.protection, {})
        path = self.driver.delivery / "panorama.tif"
        rgba = np.zeros((35, 13, 4), dtype=np.uint16)
        rgba[2, 7] = [500, 400, 300, 32768]
        rgba[33, 9] = [600, 500, 400, 65535]
        rgba[0, 0, 0] = 900
        tifffile.imwrite(path, rgba, photometric="rgb", extrasamples="unassalpha")
        overview = stage / "overview.png"
        report = panorama_pixel_evidence(path, [13, 35], overview)
        self.assertTrue(overview.is_file())
        self.assertEqual(report["visible_bounds_xyxy"], [7, 2, 10, 34])
        self.assertEqual((report["alpha_opaque"], report["alpha_soft"], report["alpha_zero"]), (1, 1, 453))
        self.assertEqual(report["transparent_pixels_with_rgb"], 1)
        save_json(stage / "export-a.json", {"status": "completed", "result": {"sha256": {str(path): digest(path)}}})
        self.assertEqual(self.driver.audit()["protected_files"], 1)
        with path.open("ab") as stream:
            stream.write(b"modified")
        with self.assertRaisesRegex(ValueError, "Protected files changed"):
            self.driver.audit()


if __name__ == "__main__":
    unittest.main()
