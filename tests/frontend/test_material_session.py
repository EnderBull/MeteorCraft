"""Exercise material import and persistence with real TIFF files."""

import hashlib
import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from tests.frontend.package_fixture import read_project, write_project
from meteorcraft_ui.application.session import ProjectSession


class MaterialSessionTest(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[2]
        cache = Path(os.environ.get("METEORCRAFT_TEST_CACHE_ROOT", root / ".cache" / "materials-data"))
        cache.mkdir(parents=True, exist_ok=True)
        temporary = TemporaryDirectory(prefix="materials-test-", dir=cache)
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name).resolve()
        self.session = ProjectSession(root)
        self.addCleanup(self.session.close)

    def write_rgb(self, relative_path, dtype=np.uint8, size=(9, 12)):
        path = self.directory / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        pixels = np.zeros((*size, 3), dtype=dtype)
        pixels[..., 0] = np.iinfo(dtype).max
        tifffile.imwrite(path, pixels, photometric="rgb")
        return path

    def test_ha_grayscale_and_independent_layer_participation(self):
        self.session.create("Hα", self.directory)
        files = []
        for dtype in (np.uint8, np.uint16):
            path = self.directory / (dtype.__name__ + ".tif")
            tifffile.imwrite(path, np.full((12, 16), 80, dtype))
            files.append(path)
        self.assertEqual(len(self.session.scan_materials(files)["issues"]), 2)
        report = self.session.apply_material_import(self.session.scan_materials(files, allow_ha=True),
                                                    "ha", self.session.material_token)
        self.assertEqual(report["added"], 2)
        first = report["affected_ids"][0]
        state = self.session.project["meteorcraft_ui"]["ha"]
        state["layers"][0].update(pairs=[{"source":[1,2],"target":[3,4]}], background_samples=[[4,5]])
        self.session.set_ha_state(state)
        self.session.set_material_enabled(first, "ha", False)
        row = self.session.project["meteorcraft_ui"]["ha"]["layers"][0]
        self.assertFalse(row["include"])
        self.assertEqual(row["pairs"], state["layers"][0]["pairs"])
        moved = self.directory / "重关联.tif"
        files[0].rename(moved)
        self.session.relink_material(first, moved)
        row = self.session.project["meteorcraft_ui"]["ha"]["layers"][0]
        self.assertEqual(row["path"], str(moved))
        self.assertEqual(row["background_samples"], [[4,5]])
        tifffile.imwrite(moved, np.full((12, 16), 14000, np.uint16))
        self.session.apply_material_import(self.session.scan_materials([moved], allow_ha=True),
                                            "ha", self.session.material_token)
        layer = self.session.project["meteorcraft_ui"]["ha"]["layers"][0]
        self.assertEqual(layer["status"], "pending")
        self.assertEqual(layer["signature"], [moved.stat().st_size, moved.stat().st_mtime_ns])
        self.assertEqual(layer["pairs"], row["pairs"])
        self.assertFalse(layer["include"])
        self.session.remove_from_material_purpose([first], "ha")
        self.assertEqual(len(self.session.project["meteorcraft_ui"]["ha"]["layers"]), 1)
        self.assertTrue(moved.is_file())

    def test_batch_import_roles_and_legacy_round_trip(self):
        existing = self.write_rgb("旧/星空.tif")
        same_name = self.write_rgb("新/星空.TIFF", np.uint16)
        other = self.write_rgb("新/流星.tif")
        gray = self.directory / "灰度.tif"
        tifffile.imwrite(gray, np.zeros((9, 12), dtype=np.uint16), photometric="minisblack")
        corrupt = self.directory / "损坏.tif"
        corrupt.write_bytes(b"not a TIFF")
        truncated = self.directory / "截断.tif"
        truncated.write_bytes(other.read_bytes()[:-24])
        renamed = self.directory / "改名.jpg"
        renamed.write_bytes(other.read_bytes())
        paths = [existing, same_name, same_name, other, gray, corrupt, truncated, renamed]
        hashes = {path: hashlib.sha256(path.read_bytes()).digest() for path in paths}

        project_path = self.directory / "旧工程.mcproj"
        calibration = {"mode": "manual", "group_id": "ungrouped", "note": "校准数据"}
        existing_record = {
            "id": "星空", "path": "旧/星空.tif", "polygons": [[[0, 0], [4, 0], [0, 4]]],
            "calibration": calibration, "custom": {"rating": 3}, "enabled": True,
        }
        old_project = {
            "schema_version": 1, "reference": "旧/星空.tif", "sources": [existing_record],
            "unknown": {"preserve": ["原字段"]},
            "local_projection": {"recipe": "配套/已有配方.json", "roll": 1.25},
            "meteorcraft_ui": {"last_page": "meteors", "other": "保留"},
        }
        write_project(project_path, old_project)
        original = project_path.read_bytes()
        self.session.open(project_path)
        token = self.session.material_token

        events = []
        scan = self.session.scan_materials(paths, lambda *event: events.append(event))
        self.assertEqual([8, 16, 16, 8], [item["bit_depth"] for item in scan["items"]])
        self.assertEqual((12, 9), (scan["items"][0]["width"], scan["items"][0]["height"]))
        self.assertEqual([str(path) for path in paths[4:]], [issue["path"] for issue in scan["issues"]])
        self.assertEqual(list(range(len(paths) + 1)), [event[0] for event in events])
        self.assertTrue(all(event[1] == len(paths) for event in events))
        self.assertFalse(self.session.dirty)

        summary = self.session.apply_material_import(scan, "base", token)
        self.assertEqual((2, 0, 2, 5), (
            summary["added"], summary["shared"], summary["duplicates"], len(summary["issues"]),
        ))
        self.assertNotIn("usage", self.session.project["sources"][0])
        self.assertEqual({"base": True}, self.session.project["meteorcraft_ui"]["material_stale"])
        self.assertEqual(original, project_path.read_bytes())

        self.session.set_material_usage("星空", "base")
        self.session.set_material_enabled("星空", "base", False)
        shared = self.session.apply_material_import(scan, "meteor", token)
        self.assertEqual((0, 3, 1), (shared["added"], shared["shared"], shared["duplicates"]))
        again = self.session.apply_material_import(scan, "base", token)
        self.assertEqual((0, 0, 4), (again["added"], again["shared"], again["duplicates"]))
        self.session.set_material_enabled("星空_2", "meteor", False)

        self.session.save()
        saved = read_project(project_path)
        self.assertEqual({
            **existing_record, "path": str(existing), "usage": "both", "base_enabled": False, "meteor_enabled": True,
        }, saved["sources"][0])
        self.assertEqual(str(existing), saved["reference"])
        self.assertEqual(old_project["unknown"], saved["unknown"])
        self.assertEqual(old_project["local_projection"], saved["local_projection"])
        self.assertEqual({
            **old_project["meteorcraft_ui"], "material_stale": {"base": True, "meteor": True},
        }, {key: value for key, value in saved["meteorcraft_ui"].items() if key != "last_import_report"})
        self.assertEqual(saved["meteorcraft_ui"]["last_import_report"]["added"], 0)
        self.assertEqual(hashes, {path: hashlib.sha256(path.read_bytes()).digest() for path in paths})
        self.assertFalse(self.session.dirty)

        self.session.close()
        self.session.open(project_path)
        sources = self.session.project["sources"]
        self.assertEqual(["星空", "星空_2", "流星"], [source["id"] for source in sources])
        self.assertEqual([str(existing), str(same_name), str(other)], [source["path"] for source in sources])
        self.assertEqual(calibration, sources[0]["calibration"])
        self.assertEqual([12, 9], sources[1]["image_size"])
        self.assertTrue(sources[1]["base_enabled"])
        self.assertFalse(sources[1]["meteor_enabled"])

    def test_worker_cancellation_and_stale_token_do_not_change_session(self):
        first = self.write_rgb("第一张.tif")
        second = self.write_rgb("第二张.tif")
        self.session.create("当前工程", self.directory)
        token = self.session.material_token
        original = self.session.project
        cancel = threading.Event()

        def progress(done, total, message):
            if done == 1:
                cancel.set()

        with ThreadPoolExecutor(max_workers=1) as worker:
            scan = worker.submit(self.session.scan_materials, [first, second], progress, cancel.is_set).result()
            self.assertTrue(scan["cancelled"])
            self.assertEqual([], scan["items"])
            self.assertTrue(self.session.apply_material_import(scan, "base", token)["cancelled"])
            self.assertEqual(original, self.session.project)
            self.assertFalse(self.session.dirty)

            complete = worker.submit(self.session.scan_materials, [first]).result()
            self.assertEqual(original, self.session.project)
            self.session.create("其他工程", self.directory)
            other = self.session.project
            self.assertTrue(self.session.apply_material_import(complete, "base", token)["cancelled"])
            self.assertEqual(other, self.session.project)
            self.assertFalse(self.session.dirty)

    def test_multi_page_rgb_is_rejected_by_scan_and_preview(self):
        path = self.directory / "双页.tif"
        pixels = np.zeros((2, 9, 12, 3), dtype=np.uint8)
        tifffile.imwrite(path, pixels, photometric="rgb")
        with tifffile.TiffFile(path) as image:
            self.assertEqual(2, len(image.pages))

        scan = self.session.scan_materials([path])
        self.assertEqual([], scan["items"])
        self.assertEqual(1, len(scan["issues"]))
        self.assertEqual(str(path), scan["issues"][0]["path"])
        self.assertIn("一个主图像页面", scan["issues"][0]["reason"])
        with self.assertRaisesRegex(ValueError, "一个主图像页面"):
            self.session.read_material_preview(path)

    def test_preview_decodes_single_page_with_shaped_metadata(self):
        path = self.directory / "单页带序列维度.tif"
        pixels = np.zeros((1, 9, 12, 3), dtype=np.uint8)
        tifffile.imwrite(path, pixels, photometric="rgb", metadata={"axes": "QYXS"})
        with tifffile.TiffFile(path) as image:
            self.assertEqual(1, len(image.pages))
            self.assertEqual(pixels.shape, image.series[0].shape)

        scan = self.session.scan_materials([path])
        self.assertEqual([], scan["issues"])
        self.assertEqual(1, len(scan["items"]))
        self.assertEqual((9, 12, 3), self.session.read_material_preview(path).shape)

    def test_preview_returns_contiguous_rgb_with_both_edges_bounded(self):
        normal = self.write_rgb("预览.tif")
        tall = self.write_rgb("长幅.tif", np.uint16, size=(1624, 40))
        for path, expected in [(normal, (9, 12, 3)), (tall, (1600, 39, 3))]:
            with self.subTest(path=path.name):
                pixels = self.session.read_material_preview(path)
                self.assertEqual(expected, pixels.shape)
                self.assertEqual(np.uint8, pixels.dtype)
                self.assertTrue(pixels.flags.c_contiguous)
                self.assertGreater(pixels[0, 0, 0], 0)
                self.assertEqual(0, pixels[0, 0, 1])
