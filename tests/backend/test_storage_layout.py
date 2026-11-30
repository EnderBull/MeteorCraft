"""Disposable cache accounting and persistent task paths."""

import os
from contextlib import ExitStack
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from meteor_align import storage


class StorageLayoutTests(unittest.TestCase):
    def setUp(self):
        directory = self.enter_tempdir()
        self.root = directory / "cache"
        self.config_home = directory / "runtime"
        env = patch.dict(os.environ, {
            "METEOR_CACHE_ROOT": str(self.root),
            "METEOR_CONFIG_HOME": str(self.config_home),
        })
        env.start()
        self.addCleanup(env.stop)
        storage.bind_project(directory / "示例工程.json")

    def enter_tempdir(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        return Path(temp.name)

    def test_defaults_use_separate_directories(self):
        with patch.dict(os.environ, clear=True), patch.object(storage, "ROOT", self.root.parent):
            self.assertEqual(storage.settings_home(), storage.ROOT / ".local/runtime")
            self.assertEqual(storage.cache_dir(), storage.ROOT / ".cache/backend")
            self.assertEqual(storage.logs_dir(), storage.ROOT / ".cache/backend-logs")
        self.assertEqual(storage.task_root(), self.root.parent / "示例工程_files")
        self.assertEqual(storage.scratch_root(), storage.task_root() / "tasks")
        self.assertFalse(self.root in storage.scratch_root().parents)

    def test_legacy_preferences_cannot_redirect_cleanup(self):
        old = self.root.parent / "old-cache"
        old.mkdir()
        storage.settings_home().joinpath("storage.json").write_text(
            '{"cache_dir": "%s", "cache_mb": 5120, "performance_mode": "eco"}'
            % old.as_posix(), encoding="utf-8"
        )
        self.assertEqual(storage.config()["performance_mode"], "eco")
        self.assertEqual(storage.cache_dir(), self.root / "backend")
        self.assertEqual(storage.PROJECT_CACHE_LIMIT, 5_000_000_000)
        with self.assertRaises(ValueError):
            storage.cache_dir("../unowned")

    def test_global_limit_and_lru_include_sibling_cache_and_logs(self):
        older = storage.cache_dir("analysis") / ("stars-" + "a" * 64 + ".npz")
        newer = storage.logs_dir() / "software-20261114.log"
        sibling = self.root / "another-task"
        sibling.mkdir()
        foreign = sibling / "keep"
        foreign.write_bytes(b"x" * 100)
        older.write_bytes(b"x" * 40)
        newer.write_bytes(b"x" * 40)
        os.utime(older, (1, 1))
        used = sum(size for _, size, _ in storage._entries(self.root))
        with patch.object(storage, "PROJECT_CACHE_LIMIT", used - 20):
            storage.enforce_limits()
        self.assertFalse(older.exists())
        self.assertTrue(newer.exists())
        self.assertTrue(foreign.exists())

    def test_active_task_prevents_cleanup_and_over_limit_write(self):
        old = storage.cache_dir("analysis") / ("stars-" + "b" * 64 + ".npz")
        old.write_bytes(b"x" * 10)
        lease = storage.begin_task()
        self.addCleanup(storage.end_task, lease)
        plan = storage.cleanup_plan("cache", all_files=True)
        with self.assertRaises(ValueError):
            storage.clean("cache", plan)
        with patch.object(storage, "PROJECT_CACHE_LIMIT", 1):
            with self.assertRaises(storage.CacheSpaceError):
                with storage.cache_write(1):
                    self.fail("超额写入获准")
        self.assertTrue(old.exists())
        storage.end_task(lease)
        self.assertFalse(storage.is_busy())
        self.assertEqual(storage.clean("cache", plan), 10)

    def test_unreadable_sibling_still_allows_private_preview_work(self):
        attempt = storage.cache_dir("viewport-detail") / "request"
        sibling = self.root / "another-task"
        sibling.mkdir()
        real_scan = os.scandir

        def scan(path):
            if isinstance(path, (str, os.PathLike)) and Path(path) == sibling:
                raise PermissionError(13, "access denied", str(sibling))
            return real_scan(path)

        with patch.object(os, "scandir", side_effect=scan):
            with self.assertRaises(storage.CacheInventoryUnavailable), storage.cache_write(1):
                self.fail("无法统计的缓存不应获准写入")
            with storage.cache_task(), ExitStack() as stack:
                project = self.root.parent / "新工程.json"
                job = storage.reserve_preview_work(stack, attempt, 4096, project)
                self.assertEqual(job.parent.parent, project.parent)
                job.mkdir()
                (job / "tile").write_bytes(b"temporary")
                self.assertFalse(attempt.exists())
            self.assertFalse(job.parent.exists())
            with patch("shutil.disk_usage", return_value=shutil.disk_usage(self.root)._replace(free=0)):
                with ExitStack() as stack, self.assertRaisesRegex(storage.CacheSpaceError, "磁盘空间不足"):
                    storage.reserve_preview_work(stack, attempt, 4096, project)
        self.assertEqual(list(attempt.parent.iterdir()), [])
        self.assertTrue(sibling.is_dir())

    def test_preview_workspace_keeps_reservation_limits(self):
        attempt = storage.cache_dir("viewport-detail") / "request"
        project = self.root.parent / "工程.json"
        with ExitStack() as stack:
            self.assertEqual(storage.reserve_preview_work(stack, attempt, 4096, project), attempt)
            self.assertEqual(storage._cache_usage()[1], 4096)
        with patch.object(storage, "PROJECT_CACHE_LIMIT", 1), ExitStack() as stack:
            with self.assertRaises(storage.CacheSpaceError):
                storage.reserve_preview_work(stack, attempt, 4096, project)
        self.assertFalse(list(project.parent.glob(".meteor-preview-*")))

    def test_reservation_shared_with_other_process_and_released_on_error(self):
        backend = storage.cache_dir()
        attempt = backend / "first"
        worker = """
import sys
from pathlib import Path
from meteor_align import storage
storage.PROJECT_CACHE_LIMIT = int(sys.argv[1])
try:
    with storage.reserve_cache(Path(sys.argv[2]), 600):
        print('reserved')
except storage.CacheSpaceError:
    print('full')
"""
        def reserve_in_process(limit):
            result = subprocess.run(
                [sys.executable, "-B", "-c", worker, str(limit), str(backend / "second")],
                capture_output=True, text=True, check=True,
            )
            return result.stdout.strip()

        with self.assertRaisesRegex(RuntimeError, "test failure"):
            with storage.reserve_cache(attempt, 700):
                attempt.mkdir()
                (attempt / "part").write_bytes(b"x" * 400)
                used, pending = storage._cache_usage()
                self.assertEqual(pending, 300)
                self.assertEqual(reserve_in_process(used + 1000), "reserved")
                self.assertEqual(reserve_in_process(used + 700), "full")
                raise RuntimeError("test failure")
        self.assertEqual(storage._cache_usage()[1], 0)
        self.assertEqual(reserve_in_process(used + 700), "reserved")

    def test_partial_lease_protects_cache_but_allows_persistent_output(self):
        backend = storage.cache_dir()
        prior = backend / "prior"
        prior.write_text("keep", encoding="utf-8")
        lease_dir = backend / "_active_tasks"
        lease_dir.mkdir()
        interrupted = lease_dir / "interrupted.json"
        interrupted.write_text('{"pid":', encoding="utf-8")

        self.assertTrue(storage.is_busy())
        plan = storage.cleanup_plan("cache", all_files=True)
        with self.assertRaises(ValueError):
            storage.clean("cache", plan)
        with self.assertLogs("meteor_align.storage", level="WARNING"):
            with storage.cache_task():
                output = storage.task_root() / "outputs" / "result.txt"
                output.write_text("completed", encoding="utf-8")
                with self.assertRaises(storage.CacheSpaceError):
                    with storage.reserve_cache(backend / "preview", 10):
                        self.fail("缓存预留绕过了未知状态")
                index = backend / "index.json"
                storage.save_cache_index(index, {"output": str(output)})
                self.assertFalse(index.exists())
        self.assertEqual(output.read_text(encoding="utf-8"), "completed")
        self.assertEqual(prior.read_text(encoding="utf-8"), "keep")
        self.assertEqual(list(lease_dir.iterdir()), [interrupted])

    def test_cache_indexes_can_be_skipped_without_losing_output(self):
        import json
        import numpy as np
        import tifffile
        from meteor_align.preview_seams import PreviewSeams
        from meteor_align.project import save_project
        output = self.root.parent / "output"
        output.mkdir()
        image = output / "result.tif"
        tifffile.imwrite(image, np.zeros((3, 2, 4), np.uint16), photometric="rgb")
        composition = (b'p f0 w2 h3 v60 S0,2,0,3\n'
                       b'# meteorcraft-render {"bounds":[[0,0],[1,2]],"layers":[],"wrap":false}\n')
        pixels = image.read_bytes()
        seams = PreviewSeams([image])
        seams.owners = np.zeros((3, 2), np.int32)
        seams.bind(composition)
        index = storage.cache_dir("detail-index") / "result.json"
        record = {"image": str(image), "ownership": str(output / "seams.npz")}
        with patch.object(storage, "PROJECT_CACHE_LIMIT", 1):
            storage.save_cache_index(index, record)
            seams.store(composition, pixels)
            Path(record["ownership"]).write_bytes(seams.serialize(composition, pixels))
            save_project(output / "report.json", record)
        saved = json.loads((output / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(Path(saved["image"]), image)
        self.assertFalse(index.exists())
        self.assertIsNone(PreviewSeams.restore([image], composition, pixels))
        restored = PreviewSeams.restore([image], composition, pixels, Path(saved["ownership"]).read_bytes())
        self.assertTrue(restored.from_project)
        np.testing.assert_array_equal(restored.owners, seams.owners)
        self.assertEqual(tifffile.imread(image).shape, (3, 2, 4))

    def test_checkpoint_rejects_cache_before_creating_folder(self):
        from meteor_align.local_checkpoint import LocalCheckpoint
        from meteor_align.preparation_cache import PreparationCache
        target = storage.cache_dir() / "job" / "checkpoints"
        for checkpoint in (LocalCheckpoint, PreparationCache):
            with self.assertRaisesRegex(ValueError, "缓存根目录之外"):
                checkpoint(target, "unused", {}, [])
        self.assertFalse(target.parent.exists())

    @unittest.skipUnless(os.name == "nt", "Windows lock")
    def test_windows_cache_lock_waits_on_contention(self):
        import errno
        import msvcrt
        with patch.object(msvcrt, "locking", side_effect=[OSError(errno.EACCES, "busy"), None]) as lock:
            with patch.object(storage.time, "sleep") as delay:
                with storage._cache_guard():
                    pass
        self.assertEqual(lock.call_count, 2)
        delay.assert_called_once()

    def test_junction_is_not_scanned_or_cleaned(self):
        from meteor_align.reuse_cache import ReuseCache, project_folder
        backend = project_folder()
        outside = self.root.parent / "persistent"
        outside.mkdir()
        original = outside / "keep"
        original.write_bytes(b"persistent")
        linked = backend / "linked"
        if os.name == "nt":
            result = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(linked), str(outside)],
                capture_output=True,
            )
            if result.returncode:
                self.skipTest("目录联接不可用")
        else:
            linked.symlink_to(outside, target_is_directory=True)
        try:
            self.assertEqual(storage.files("cache"), [])
            with self.assertRaises(ValueError):
                ReuseCache("linked/new", 1)
            self.assertFalse((outside / "new").exists())
            storage.clean("cache", [(linked / "keep", 10, original.stat().st_mtime_ns)])
            self.assertEqual(original.read_bytes(), b"persistent")
            project = storage.task_root()
            tasks = project / "tasks"
            if os.name == "nt":
                subprocess.run(["cmd", "/c", "mklink", "/J", str(tasks), str(backend)],
                               capture_output=True, check=True)
            else:
                tasks.symlink_to(backend, target_is_directory=True)
            try:
                with self.assertRaisesRegex(ValueError, "缓存根目录之外"):
                    storage.scratch_root()
            finally:
                if os.name == "nt":
                    tasks.rmdir()
                else:
                    tasks.unlink()
        finally:
            if os.name == "nt":
                linked.rmdir()
            else:
                linked.unlink()


if __name__ == "__main__":
    unittest.main()
