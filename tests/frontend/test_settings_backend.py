"""Settings reuse the active backend configuration and guard disposable cleanup."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from meteorcraft_ui.backend.settings import SettingsBackend


class SettingsBackendTest(unittest.TestCase):
    def setUp(self):
        self.project_root = Path(__file__).resolve().parents[2]
        cache = Path(os.environ.get("METEORCRAFT_TEST_CACHE_ROOT", self.project_root / ".cache" / "settings-data"))
        cache.mkdir(parents=True, exist_ok=True)
        fixture = TemporaryDirectory(prefix="settings-", dir=cache)
        self.addCleanup(fixture.cleanup)
        self.folder = Path(fixture.name)
        self.cache = self.folder / "cache"
        self.settings = self.folder / "settings"
        environment = patch.dict(os.environ, {"METEOR_CACHE_ROOT": str(self.cache),
                                              "METEOR_CONFIG_HOME": str(self.settings),
                                              "PYTHONIOENCODING": "utf-8"})
        environment.start()
        self.addCleanup(environment.stop)
        self.backend = SettingsBackend(self.project_root)
        self.storage = self.backend.storage

    def test_software_diagnostics_capture_errors_without_exporting_other_files(self):
        from meteorcraft_ui import diagnostics
        from meteorcraft_ui.application.processing_tasks import ProcessingThread

        destination = self.folder / "share.log"
        self.assertIn("暂无", self.backend.diagnostic_log(destination))
        log_dir = self.storage.logs_dir()
        (log_dir / "project-private.json").write_text("MUST NOT EXPORT", encoding="utf-8")

        def fail(report, cancelled):
            raise RuntimeError("测试：天空遮罩读取失败")

        worker = ProcessingThread(fail)
        worker.run()
        self.assertIn("天空遮罩", worker.error)
        previous = Mock()
        with patch.object(sys, "excepthook", previous), diagnostics.capture_uncaught():
            try:
                raise ValueError("测试：未知异常")
            except ValueError:
                sys.excepthook(*sys.exc_info())
            previous.assert_called_once()

        payload = self.backend.diagnostic_log(destination)
        self.assertIn("RuntimeError: 测试：天空遮罩读取失败", payload)
        self.assertIn("test_settings_backend.py:", payload)
        self.assertIn("[未处理异常] ValueError: 测试：未知异常", payload)
        self.assertNotIn("MUST NOT EXPORT", payload)
        with self.assertRaisesRegex(ValueError, "目录之外"):
            self.backend.diagnostic_log(log_dir / "export.log")

    def test_wheel_detail_can_be_disabled_while_rendering(self):
        self.assertTrue(self.backend.load()["wheel_detail"])
        with patch.object(self.storage, "_is_busy", return_value=True):
            self.backend.save({"wheel_detail": False})
            with self.assertRaises(ValueError):
                self.backend.save({"wheel_detail": True, "performance_mode": "eco"})
        self.assertFalse(self.backend.load()["wheel_detail"])

    def test_config_reloads_real_worker_policy_and_preserves_corrupt_settings(self):
        initial = self.backend.load()
        self.assertEqual(initial["performance_mode"], "auto")
        self.assertEqual(initial["cache_limit_bytes"], 5_000_000_000)
        self.assertEqual(Path(initial["cache_dir"]), self.cache / "backend")
        current = self.backend.save({"performance_mode": "eco", "cache_mb": 25, "logs_mb": 32, "max_workers": 3})
        self.assertEqual(current["effective_workers"], 1)
        self.assertEqual(SettingsBackend(self.project_root).load(), current)
        code = "from meteor_align.performance import workers; print(workers())"
        child = subprocess.run([sys.executable, "-B", "-c", code], cwd=self.project_root,
                               capture_output=True, encoding="utf-8", timeout=15, check=True)
        self.assertEqual(child.stdout.strip(), "1")
        with patch.object(self.backend.performance, "available_memory", return_value=32 * 1024 ** 3), \
                patch.object(self.backend.performance.os, "cpu_count", return_value=12):
            self.assertEqual(self.backend.save({"performance_mode": "custom"})["effective_workers"], 3)
        path = self.settings / "storage.json"
        content = path.read_bytes()
        for patch_value in ({"cache_dir": "X:/other"}, {"max_workers": True}, {"cache_mb": 5120}):
            with self.assertRaises(ValueError):
                self.backend.save(patch_value)
            self.assertEqual(path.read_bytes(), content)
        for invalid in ('{"cache_mb":', '[]', '{"max_workers": "4"}', '{"performance_mode": "unknown"}'):
            path.write_text(invalid, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "无法读取设置"):
                self.backend.load()
            with self.assertRaisesRegex(ValueError, "无法读取设置"):
                self.backend.save({"cache_mb": 32})
            self.assertEqual(path.read_text(encoding="utf-8"), invalid)

    def test_confirmed_cleanup_limits_paths_and_rechecks_current_candidates(self):
        backend = self.storage.cache_dir("analysis")
        image_cache = backend / ("stars-" + "a" * 64 + ".npz")
        image_cache.write_bytes(b"old cache")
        unknown = backend / "user.tif"
        unknown.write_bytes(b"must keep")
        logs = self.storage.logs_dir()
        log = logs / "software-20261114.log"
        log.write_bytes(b"log record")
        foreign = self.cache / "another-agent.bin"
        foreign.write_bytes(b"separate allocation")
        checkpoint = self.folder / "project_files" / "checkpoints"
        checkpoint.mkdir(parents=True)
        payload = checkpoint / "frame.npz"
        payload.write_bytes(b"necessary dependency")

        cache_usage = self.backend.usage("cache")
        self.assertEqual(cache_usage["bytes"], image_cache.stat().st_size + unknown.stat().st_size)
        self.assertGreater(cache_usage["project_cache_bytes"], cache_usage["bytes"])
        self.assertGreater(cache_usage["filesystem_free_bytes"], 0)
        plan = self.backend.plan_cleanup("cache")
        self.assertEqual([item["path"] for item in plan["items"]], [str(image_cache)])
        replacement = backend / "moved.npz"
        old_stat = image_cache.stat()
        image_cache.rename(replacement)
        image_cache.write_bytes(b"new cache")
        os.utime(image_cache, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "已变化"):
            self.backend.apply_cleanup(plan)
        self.assertEqual(image_cache.read_bytes(), b"new cache")
        plan = self.backend.plan_cleanup("cache")
        arrived = backend / ("sky-" + "b" * 64 + ".npz")
        arrived.write_bytes(b"new since confirmation")
        cleaned = self.backend.apply_cleanup(plan)
        self.assertEqual((cleaned["removed_count"], cleaned["removed_bytes"]), (1, 9))
        self.assertTrue(arrived.exists())
        self.assertTrue(log.exists())
        self.assertTrue(foreign.exists())
        self.assertTrue(unknown.exists())
        self.assertTrue(payload.exists())
        self.assertEqual(self.backend.apply_cleanup(self.backend.plan_cleanup("logs"))["removed_count"], 1)
        self.assertFalse(log.exists())

    def test_cross_process_lease_blocks_mutation_and_link_contents_are_excluded(self):
        scan = self.storage.cache_dir("analysis")
        outside = self.folder / "outside"
        outside.mkdir()
        original = outside / ("sky-" + "c" * 64 + ".npz")
        original.write_bytes(b"original image")
        hardlink = scan / original.name
        os.link(original, hardlink)
        self.assertEqual(self.backend.plan_cleanup("cache")["items"], [])
        legitimate = scan / ("stars-" + "c" * 64 + ".npz")
        legitimate.write_bytes(b"managed")
        plan = self.backend.plan_cleanup("cache")
        child = subprocess.Popen([sys.executable, "-B", "-c", """
import sys
from meteor_align import storage
slot = storage.begin_task()
try:
    print('ready', flush=True)
    sys.stdin.readline()
finally:
    storage.end_task(slot)
"""], cwd=self.project_root, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            self.assertEqual(child.stdout.readline().strip(), "ready")
            self.assertTrue(self.backend.load()["busy"])
            with self.assertRaisesRegex(ValueError, "任务正在运行"):
                self.backend.save({"performance_mode": "eco"})
            with self.assertRaisesRegex(ValueError, "任务正在运行"):
                self.backend.plan_cleanup("cache")
            with self.assertRaisesRegex(ValueError, "任务正在运行"):
                self.backend.apply_cleanup(plan)
        finally:
            child.communicate("end\n", timeout=15)
        self.assertEqual(child.returncode, 0)
        self.assertFalse(self.backend.load()["busy"])
        self.assertEqual(self.backend.apply_cleanup(plan)["removed_count"], 1)
        self.assertEqual(original.read_bytes(), b"original image")
        self.assertTrue(hardlink.exists())

    def test_lower_cache_quota_evicts_only_known_disposable_files(self):
        managed = self.storage.cache_dir("analysis")
        unknown = managed / "user-supplied.tif"
        with unknown.open("wb") as stream:
            stream.write(b"original source data")
            stream.truncate(11 * 1024 ** 2)
        os.utime(unknown, (1, 1))
        known = managed / ("stars-" + "d" * 64 + ".npz")
        known.write_bytes(b"regenerable")
        original = self.folder / "unrelated-original.npz"
        original.write_bytes(b"keep both names")
        hardlink = managed / ("sky-" + "d" * 64 + ".npz")
        os.link(original, hardlink)
        self.backend.save({"cache_mb": 10})
        self.assertTrue(known.is_file())

        # The next background task may proceed, but its optional cache writes cannot exceed the quota.
        lease = self.storage.begin_task()
        try:
            self.assertFalse(known.exists())
            with self.assertRaisesRegex(self.storage.CacheSpaceError, "处理缓存超过设置上限"):
                with self.storage.cache_write(1):
                    self.fail("超配额缓存写入获准")
        finally:
            self.storage.end_task(lease)
        with self.assertRaisesRegex(self.storage.CacheSpaceError, "处理缓存超过设置上限"):
            self.storage.enforce_limits()
        self.storage.log_event("日志仍可写入")
        self.assertEqual(unknown.stat().st_size, 11 * 1024 ** 2)
        self.assertGreater(self.backend.usage("cache")["bytes"], 10 * 1024 ** 2)
        self.assertEqual(hardlink.read_bytes(), b"keep both names")
        self.assertEqual(original.read_bytes(), hardlink.read_bytes())
