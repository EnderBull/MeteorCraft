"""Exercise project sessions against the configured real calculation backend."""

from base64 import b64encode
from hashlib import sha256
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from meteor_align.project import signature
from meteorcraft_ui.application.session import ProjectError, ProjectSession
from tests.frontend.package_fixture import read_project, write_project
from meteorcraft_ui.stitching import _saved_alignment, _signature, _SOLVER


class ProjectSessionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend_root = Path(__file__).resolve().parents[2]
        cls.cache = Path(os.environ.get(
            "METEORCRAFT_TEST_CACHE_ROOT", cls.backend_root / ".cache" / "entry-migration"
        ))
        cls.cache.mkdir(parents=True, exist_ok=True)

    def setUp(self):
        temporary = TemporaryDirectory(prefix="meteorcraft-session-test-", dir=self.cache)
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name).resolve()
        self.session = self.new_session()

    def new_session(self):
        session = ProjectSession(self.backend_root)
        self.addCleanup(session.close)
        return session

    def test_ha_inputs_and_settings_survive_save_as(self):
        self.session.create("原工程", self.directory)
        base = self.directory / "外部底图.tif"
        base.write_bytes(b"base")
        original = self.session.path
        old_assets = self.session.files_dir / "layers"
        old_assets.mkdir()
        ha = old_assets / "天鹅座.tif"
        ha.write_bytes(b"ha")
        mask = old_assets / "地景遮罩.tif"
        mask.write_bytes(b"mask")
        state = {"base": {"kind": "external", "path": str(base), "signature": signature(base)[1:]},
                 "layers": [{"path": str(ha), "signature": signature(ha)[1:], "model": {"kind": "identity"}}],
                 "settings": {"mask_path": str(mask), "strength": 60}}
        self.session.set_ha_state(state)
        self.session.set_last_page("ha")
        self.session.save()
        self.session.close()
        self.session.open(original)
        destination = self.directory / "副本.mcproj"
        self.session.save_as(destination)
        self.session.close()
        self.session.open(destination)
        cloned = self.session.project["meteorcraft_ui"]["ha"]
        copied_assets = self.session.files_dir / "layers"
        self.assertEqual(cloned["layers"][0]["path"], str(copied_assets / ha.name))
        self.assertEqual(cloned["settings"]["mask_path"], str(copied_assets / mask.name))
        self.assertEqual((copied_assets / ha.name).read_bytes(), b"ha")
        self.assertEqual((copied_assets / mask.name).read_bytes(), b"mask")
        self.assertEqual(cloned["base"], state["base"])
        self.assertEqual(cloned["layers"][0]["signature"], signature(copied_assets / ha.name)[1:])
        self.assertEqual(cloned["layers"][0]["model"], {"kind": "identity"})
        self.assertEqual(cloned["settings"]["strength"], 60)
        self.assertEqual(self.session.last_page, "ha")

    def test_camera_solution_survives_save_as_and_checks_order_identity_and_payload(self):
        paths = [self.directory / name for name in ("原片一.tif", "原片二.tif")]
        for path in paths:
            path.write_bytes(b"image")
        signatures = _signature(paths)
        pto = b'Chinese path bytes: \xbd\xd3\r\n'
        record = {"solver": _SOLVER, "sources": [list(item) for item in signatures],
                  "pto": b64encode(pto).decode("ascii"), "sha256": sha256(pto).hexdigest()}
        self.session.create("测试", self.directory)
        self.session.store_camera_solution(record)
        self.session.save()
        destination = self.directory / "另存.mcproj"
        self.session.save_as(destination)
        self.session.close()
        self.session.open(destination)
        project = self.session.project
        self.assertEqual(_saved_alignment(project, signatures), pto)
        previous = {**record, "solver": "hugin-assistant-v1"}
        self.assertEqual(_saved_alignment({"meteorcraft_ui": {"camera_solution": previous}}, signatures), pto)
        self.assertIsNone(_saved_alignment(project, signatures[::-1]))
        paths[0].write_bytes(b"other image")
        self.assertIsNone(_saved_alignment(project, _signature(paths)))
        for field, bad in (("solver", "different"), ("sha256", ""), ("pto", "!")):
            with self.subTest(field=field):
                invalid = {"meteorcraft_ui": {"camera_solution": {**record, field: bad}}}
                self.assertIsNone(_saved_alignment(invalid, signatures))

    def test_create_save_and_reopen_with_real_backend(self):
        self.session.create("流星工程", self.directory)
        path = self.directory / "流星工程.mcproj"
        self.assertEqual(path, self.session.path)
        self.assertEqual("流星工程", self.session.name)
        self.assertTrue(self.session.files_dir.is_dir())
        self.assertFalse((self.directory / "流星工程_files").exists())
        self.assertEqual(1, self.session.project["schema_version"])
        self.assertEqual([], self.session.project["sources"])
        self.assertFalse(self.session.dirty)

        snapshot = self.session.project
        snapshot["name"] = "外部编辑"
        self.assertEqual("流星工程", self.session.name)
        self.session.set_last_page("panorama")
        self.assertTrue(self.session.dirty)
        self.session.open(path)
        self.assertTrue(self.session.dirty)
        self.session.save()
        self.assertFalse(self.session.dirty)
        self.session.set_last_page("meteors")
        self.session.save()
        self.session.close()

        self.assertEqual("meteors", read_project(path)["meteorcraft_ui"]["last_page"])
        self.session.open(path)
        self.assertEqual("meteors", self.session.last_page)
        self.assertFalse(self.session.dirty)

    def test_create_refuses_existing_project_and_ignores_unrelated_directory(self):
        self.session.create("当前工程", self.directory)
        self.session.set_last_page("settings")
        existing = self.directory / "重复.mcproj"
        existing.write_bytes(b"original")
        files = self.directory / "仅有数据_files"
        files.mkdir()
        marker = files / "old-data"
        marker.write_bytes(b"data")

        with self.assertRaises(ProjectError):
            self.session.create("重复", self.directory)
        self.assertEqual("当前工程", self.session.name)
        self.assertTrue(self.session.dirty)
        self.session.create("仅有数据", self.directory)
        self.assertEqual(b"original", existing.read_bytes())
        self.assertFalse((self.directory / "重复_files").exists())
        self.assertEqual(b"data", marker.read_bytes())
        self.assertTrue((self.directory / "仅有数据.mcproj").is_file())

    def test_invalid_names_and_damaged_projects_preserve_active_session(self):
        self.session.create("当前工程", self.directory)
        self.session.set_last_page("export")
        for name in ("", "  ", "AUX.照片", "COM¹", "a/b", "a:", "a\x00b", "末尾.", "末尾 "):
            with self.subTest(name=name), self.assertRaises(ProjectError):
                self.session.create(name, self.directory)
        invalid = self.directory / "损坏.mcproj"
        for content in (b"{", b"\xff", b"[]"):
            invalid.write_bytes(content)
            with self.subTest(content=content), self.assertRaisesRegex(ProjectError, "工程包"):
                self.session.open(invalid)
        self.assertEqual("当前工程", self.session.name)
        self.assertEqual("export", self.session.last_page)
        self.assertTrue(self.session.dirty)

        contender = self.new_session()
        with self.assertRaisesRegex(ProjectError, "另一个"):
            contender.open(self.session.path)
        write_project(invalid, {"schema_version": 1, "sources": []})
        contender.open(invalid)
        self.assertEqual(invalid, contender.path)

    def test_legacy_source_usage_and_unknown_fields_are_preserved(self):
        path = self.directory / "旧工程.mcproj"
        original = {
            "schema_version": 1,
            "name": "旧工程",
            "reference": "素材/底图.tif",
            "sources": [
                {"id": "已确认", "path": "素材/底图.tif", "usage": "both",
                 "base_enabled": True, "meteor_enabled": False, "custom": {"rating": 3}},
                {"id": "待确认", "path": "素材/流星.tif"},
            ],
            "unknown": ["保留", 1],
            "meteorcraft_ui": {"last_page": "future", "other": {"preserve": True}},
        }
        write_project(path, original)

        self.session.open(path)
        self.assertEqual("materials", self.session.last_page)
        self.assertEqual("both", self.session.project["sources"][0]["usage"])
        self.assertNotIn("usage", self.session.project["sources"][1])
        self.session.set_last_page("meteors")
        self.session.save()

        original["meteorcraft_ui"]["last_page"] = "meteors"
        original["reference"] = str(self.directory / original["reference"])
        for source in original["sources"]:
            source["path"] = str(self.directory / source["path"])
        self.assertEqual(original, read_project(path))

    def test_save_refuses_external_replacement_and_preserves_dirty_state(self):
        self.session.create("当前工程", self.directory)
        self.session.set_last_page("settings")
        path = self.session.path
        stat = path.stat()
        previous = path.read_bytes()
        replacement = previous.replace(b"materials", b"panorama ")
        path.write_bytes(replacement)
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))

        with self.assertRaisesRegex(ProjectError, "其他程序修改"):
            self.session.save()
        self.assertEqual(replacement, path.read_bytes())
        self.assertTrue(self.session.dirty)
        self.assertEqual("settings", self.session.last_page)

    def test_failed_package_write_keeps_disk_and_session(self):
        self.session.create("当前工程", self.directory)
        self.session.set_last_page("settings")
        path = self.session.path
        previous = path.read_bytes()

        with patch("meteorcraft_ui.application.project_package._WorkspaceAssets.write",
                   side_effect=OSError("simulated write error")):
            with self.assertRaisesRegex(ProjectError, "无法保存"):
                self.session.save()
            with self.assertRaisesRegex(ProjectError, "无法创建"):
                self.session.create("第二工程", self.directory)

        self.assertEqual(previous, path.read_bytes())
        self.assertTrue(self.session.dirty)
        self.assertEqual("settings", self.session.last_page)
        self.assertFalse((self.directory / "第二工程.mcproj").exists())
        self.assertFalse((self.directory / "第二工程_files").exists())
        self.assertEqual([], list(self.directory.glob(".meteorcraft-save-*")))

    def test_only_one_session_can_hold_a_project_and_switch_releases_it(self):
        self.session.create("当前工程", self.directory)
        path = self.session.path
        contender = self.new_session()
        contender.create("其他工程", self.directory)
        contender.set_last_page("settings")

        with self.assertRaisesRegex(ProjectError, "另一个"):
            contender.open(path)
        self.assertEqual("其他工程", contender.name)
        self.assertTrue(contender.dirty)
        other_path = contender.path
        self.session.close()
        contender.open(path)
        self.assertEqual(path, contender.path)
        self.session.open(other_path)
        self.assertEqual(other_path, self.session.path)


if __name__ == "__main__":
    unittest.main()
