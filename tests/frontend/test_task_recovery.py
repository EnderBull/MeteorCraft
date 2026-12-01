"""Validate task history metadata and snapshot recovery destinations."""

import hashlib
import json
import unittest
from unittest.mock import Mock, patch

from tests.frontend import test_preparation_session
from meteorcraft_ui.application.project_package import read_package, write_package
from meteorcraft_ui.application.tasks import TaskStore
from meteorcraft_ui.backend.tasks import resume_request
from meteorcraft_ui.recovery import RecoveryController, _available_recovery_path


class TaskRecoveryTest(unittest.TestCase):
    setUp = test_preparation_session.PreparationSessionTest.setUp
    _open = test_preparation_session.PreparationSessionTest._open

    def test_packing_preserves_invalid_checkpoint_keys(self):
        files = self.directory / "before"
        task = files / "outputs" / ("export_run-" + "a" * 32)
        checkpoints = task / "checkpoints"
        checkpoints.mkdir(parents=True)
        request = checkpoints / "request.json"
        pointer = checkpoints / "checkpoint.json"
        binding = {"recipe": str(task)}
        key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
        for request_key, pointer_key in ((key, "bad-slot"), ("bad-request", "bad-request")):
            with self.subTest(request_key=request_key):
                request.write_text(json.dumps({"binding": binding, "key": request_key}), encoding="utf-8")
                pointer.write_text(json.dumps({"key": pointer_key}), encoding="utf-8")
                write_package(self.path, {"output": str(task)}, files)
                target = self.directory / pointer_key
                read_package(self.path, target)
                restored = target / checkpoints.relative_to(files)
                saved = json.loads((restored / request.name).read_bytes())
                self.assertEqual(json.loads((restored / pointer.name).read_bytes())["key"], pointer_key)
                current = hashlib.sha256(json.dumps(saved["binding"], sort_keys=True).encode()).hexdigest()
                self.assertEqual(saved["key"] == current, request_key == key)

    def test_recovery_suggestion_skips_only_existing_packages(self):
        first = self.directory / "旧工程-恢复.mcproj"
        second = self.directory / "旧工程-恢复2.mcproj"
        self.assertEqual(_available_recovery_path(self.path), first)
        first.touch()
        self.assertEqual(_available_recovery_path(self.path), second)
        second.with_name("旧工程-恢复2_files").mkdir()
        self.assertEqual(_available_recovery_path(self.path), second)
        second.touch()
        self.assertEqual(_available_recovery_path(self.path), self.directory / "旧工程-恢复3.mcproj")

    def test_manual_recovery_collisions_reprompt_in_selected_folder(self):
        folder = self.directory / "副本"
        folder.mkdir()
        existing = folder / "旧工程-恢复.mcproj"
        existing.touch()
        (folder / "旧工程-恢复2.mcproj").touch()
        available = folder / "旧工程-恢复3.mcproj"
        choices = [(str(existing.with_suffix("")), ""), (str(folder / "旧工程-恢复2.mcproj"), ""), (str(available), "")]
        record = {"id": "snapshot", "source_path": str(self.path)}
        controller = Mock()
        with patch("meteorcraft_ui.recovery.QtWidgets.QFileDialog.getSaveFileName", side_effect=choices) as dialog, \
             patch("meteorcraft_ui.recovery.QtWidgets.QMessageBox.warning") as warning:
            RecoveryController._choose_destination(controller, record)
        self.assertEqual([call.args[2] for call in dialog.call_args_list],
                         [str(self.directory / existing.name), str(available), str(available)])
        self.assertEqual(warning.call_count, 2)
        self.assertIn("不会覆盖", warning.call_args.args[2])
        controller.restore.assert_called_once_with("snapshot", available)

    def test_history_uses_typed_internal_paths_and_refuses_arbitrary_output(self):
        self._open()
        store = TaskStore(self.session.files_dir)
        task = store.begin("export_run")
        store.progress(task, 12, 16, "写入")
        store.launched(task, {"output": str(self.directory)})
        reopened = TaskStore(self.session.files_dir)
        self.assertEqual(reopened.get(task)["state"], "unconfirmed")
        self.assertEqual(reopened.get(task)["output"], "")
        store.finish(task, {"state": "completed", "message": "已导出", "output": str(self.directory), "process": ["ignored"]})
        row = reopened.records()[0]
        self.assertEqual((row["state"], row["done"], row["total"]), ("completed", 16, 16))
        self.assertEqual((row["phase"], row["message"]), ("写入", "已导出"))
        self.assertNotIn("process", row)
        with self.assertRaises(ValueError):
            resume_request({"kind": "adopt", "path": self.path}, row)
