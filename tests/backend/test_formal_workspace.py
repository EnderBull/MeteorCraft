"""Tests for formal export reservations and crash recovery."""


import os
from pathlib import Path
import shutil
from subprocess import Popen
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from meteor_align import storage


from meteor_align import formal_workspace as engine


class FormalWorkspaceTests(unittest.TestCase):
    def setUp(self):
        temp = self.enter_temporary_directory()
        self.root = Path(temp).resolve()
        self.config = self.root / "settings"
        self.output = self.root / "output"
        self.work = self.root / "work"
        self.output.mkdir()
        self.work.mkdir()
        self.destination = self.output / "留空的全景.tif"
        self.start_patch(patch.object(engine, "ROOT", self.root / "project"))
        self.start_patch(patch.dict(os.environ, {
            "METEOR_CONFIG_HOME": str(self.config),
            "METEOR_CACHE_ROOT": str(self.root / "cache"),
        }))

    def start_patch(self, patcher):
        patcher.start()
        self.addCleanup(patcher.stop)

    def enter_temporary_directory(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        return temporary.name

    def test_exception_cleans_only_the_registered_paths(self):
        sibling = self.work / "unrelated.txt"
        sibling.write_bytes(b"keep")
        with self.assertRaises(InterruptedError):
            with engine.workspace(self.destination, self.work, 1, 1) as (work, stage):
                self.assertEqual(work.parent, self.work)
                self.assertEqual(stage.parent, self.destination.parent)
                self.assertEqual(list(work.iterdir()), [])
                self.assertFalse(os.path.lexists(stage))
                self.assertEqual(engine.recover_workspaces(), 0)
                (work / "remap.tif").write_bytes(b"temp")
                stage.write_bytes(b"temp")
                raise InterruptedError()
        self.assertFalse(work.exists())
        self.assertFalse(stage.exists())
        self.assertEqual(sibling.read_bytes(), b"keep")

    def test_default_work_directory_and_final_hard_link(self):
        with engine.workspace(self.destination, None, 1, 1) as (work, stage):
            self.assertEqual(work.parent, self.destination.parent)
            stage.write_bytes(b"image")
            if os.name == "nt":
                stage.rename(self.destination)
            else:
                os.link(stage, self.destination)
        self.assertEqual(self.destination.read_bytes(), b"image")
        self.assertFalse(stage.exists())

    def test_pair_directory_cancel_then_publish(self):
        with self.assertRaises(InterruptedError):
            with engine.workspace(self.destination, self.work, 1, 1, directory_output=True) as (work, stage):
                (stage / "layer.tif").write_bytes(b"partial")
                raise InterruptedError()
        self.assertFalse(stage.exists())
        self.assertFalse(work.exists())
        self.assertFalse(self.destination.exists())
        with engine.workspace(self.destination, self.work, 1, 1, directory_output=True) as (work, stage):
            for name in ("layer.tif", "composite.tif"):
                (stage / name).write_bytes(b"complete")
            stage.rename(self.destination)
        self.assertFalse(work.exists())
        self.assertCountEqual([p.name for p in self.destination.iterdir()], ["layer.tif", "composite.tif"])

    def test_cache_and_existing_destination_are_rejected(self):
        disallowed = storage.cache_root() / "job"
        disallowed.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "项目缓存之外"):
            with engine.workspace(self.destination, disallowed, 0, 0):
                self.fail()
        self.destination.write_bytes(b"original")
        with self.assertRaises(FileExistsError):
            with engine.workspace(self.destination, self.work, 0, 0):
                self.fail()
        self.assertEqual(self.destination.read_bytes(), b"original")

    def test_same_volume_and_concurrent_reservation_are_added(self):
        usage = shutil.disk_usage(self.work)
        with patch.object(engine.shutil, "disk_usage", return_value=usage._replace(free=engine._RESERVE + 8)):
            with self.assertRaisesRegex(ValueError, "空间不足"):
                with engine.workspace(self.destination, self.work, 5, 4):
                    self.fail()
            with engine.workspace(self.destination, self.work, 5, 3):
                with self.assertRaisesRegex(ValueError, "空间不足"):
                    with engine.workspace(self.destination, self.work, 0, 1):
                        self.fail()

    def test_separate_volume_has_its_own_margin(self):
        usage = shutil.disk_usage(self.work)
        record = dict(work_parent_id=[1, 0, 0], output_parent_id=[2, 0, 0], work_bytes=7, output_bytes=3)

        def disk_usage(path):
            return usage._replace(free=engine._RESERVE + (7 if path == self.work else 3))

        with patch.object(engine.shutil, "disk_usage", side_effect=disk_usage):
            engine._check_space(self.work, self.output, record, [])
            record["output_bytes"] += 1
            with self.assertRaisesRegex(ValueError, "空间不足"):
                engine._check_space(self.work, self.output, record, [])

    def test_pid_reuse_and_directory_identity_prevent_deleting_replacement(self):
        with patch.object(engine, "_native_running", return_value=True), self.assertLogs(engine.__name__):
            with engine.workspace(self.destination, self.work, 1, 1) as (work, stage):
                pass
        displaced = self.work / "move-away"
        work.rename(displaced)
        work.mkdir()
        (work / "preserve.txt").write_bytes(b"preserve")
        with patch.object(engine, "_process_birth", return_value=1), \
                patch.object(engine, "_native_running", return_value=False), self.assertLogs(engine.__name__):
            self.assertEqual(engine.recover_workspaces(), 0)
        self.assertEqual((work / "preserve.txt").read_bytes(), b"preserve")
        work.joinpath("preserve.txt").unlink()
        work.rmdir()
        displaced.rename(work)
        with patch.object(engine, "_process_birth", return_value=1), \
                patch.object(engine, "_native_running", return_value=False):
            self.assertEqual(engine.recover_workspaces(), 1)
        self.assertFalse(stage.exists())

    @unittest.skipUnless(os.name == "nt", "Windows junction path")
    def test_junctions_in_parent_and_work_tree_cannot_redirect_cleanup(self):
        from _winapi import CreateJunction

        outside = self.root / "private"
        outside.mkdir()
        keep = outside / "original.txt"
        keep.write_bytes(b"untouched")
        alias = self.root / "alias"
        CreateJunction(str(outside), str(alias))
        with self.assertRaisesRegex(ValueError, "链接状态无效"):
            with engine.workspace(self.destination, alias, 1, 1):
                self.fail()
        alias.rmdir()
        with self.assertLogs(engine.__name__):
            with engine.workspace(self.destination, self.work, 1, 1) as (work, stage):
                stage.write_bytes(b"partial")
                nested = work / "junction"
                CreateJunction(str(outside), str(nested))
        self.assertEqual(keep.read_bytes(), b"untouched")
        self.assertTrue(stage.exists())
        nested.rmdir()
        with patch.object(engine, "_process_birth", return_value=None), patch.object(engine, "_native_running", return_value=False):
            self.assertEqual(engine.recover_workspaces(), 1)
        self.assertEqual(keep.read_bytes(), b"untouched")

    def test_process_death_recovery_defers_while_native_is_active(self):
        ready = self.root / "ready"
        script = """
from meteor_align import formal_workspace as engine
import os
from pathlib import Path
import sys
from time import sleep
engine.ROOT = Path(sys.argv[1]) / "project"
with engine.workspace(Path(sys.argv[2]), Path(sys.argv[3]), 1, 1) as (work, stage):
    (work / "remap").write_bytes(b"partial")
    stage.write_bytes(b"partial")
    Path(sys.argv[4]).touch()
    sleep(30)
"""
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        env["PYTHONPATH"] = os.pathsep.join((str(storage.ROOT), env.get("PYTHONPATH", "")))
        with Popen([sys.executable, "-c", script, str(self.root),
                    str(self.destination), str(self.work), str(ready)], env=env, cwd=self.root) as child:
            try:
                deadline = time.monotonic() + 10
                while not ready.exists() and child.poll() is None and time.monotonic() < deadline:
                    time.sleep(.025)
                self.assertTrue(ready.exists())
                self.assertEqual(engine.recover_workspaces(), 0)
                self.assertEqual(len(list(self.work.iterdir())), 1)
            finally:
                child.kill()
                child.wait()
        with patch.object(engine, "_native_running", return_value=True):
            self.assertEqual(engine.recover_workspaces(), 0)
            self.assertEqual(len(list(self.output.glob("*.part"))), 1)
        with patch.object(engine, "_native_running", return_value=False):
            self.assertEqual(engine.recover_workspaces(), 1)
        self.assertEqual(list(self.work.iterdir()), [])
        self.assertEqual(list(self.output.iterdir()), [])


if __name__ == "__main__":
    unittest.main()

