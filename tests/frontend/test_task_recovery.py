"""Validate task history metadata and snapshot recovery destinations."""

import unittest
from unittest.mock import Mock, patch

from tests.frontend import test_preparation_session
from meteorcraft_ui.application.tasks import TaskStore
from meteorcraft_ui.backend.tasks import resume_request
from meteorcraft_ui.recovery import RecoveryController, _available_recovery_path


class TaskRecoveryTest(unittest.TestCase):
    setUp = test_preparation_session.PreparationSessionTest.setUp
    _open = test_preparation_session.PreparationSessionTest._open

    def test_recovery_suggestion_skips_project_and_orphan_folder(self):
        first = self.directory / "旧工程-恢复.json"
        second = self.directory / "旧工程-恢复2.json"
        self.assertEqual(_available_recovery_path(self.path), first)
        first.touch()
        self.assertEqual(_available_recovery_path(self.path), second)
        second.with_name("旧工程-恢复2_files").mkdir()
        self.assertEqual(_available_recovery_path(self.path), self.directory / "旧工程-恢复3.json")

    def test_manual_recovery_collisions_reprompt_in_selected_folder(self):
        folder = self.directory / "副本"
        folder.mkdir()
        existing = folder / "旧工程-恢复.json"
        existing.touch()
        (folder / "旧工程-恢复2_files").mkdir()
        available = folder / "旧工程-恢复3.json"
        choices = [(str(existing.with_suffix("")), ""), (str(folder / "旧工程-恢复2.json"), ""), (str(available), "")]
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
        store = TaskStore(self.path)
        task = store.begin("export_run")
        store.progress(task, 12, 16, "写入")
        store.launched(task, {"output": str(self.directory)})
        reopened = TaskStore(self.path)
        self.assertEqual(reopened.get(task)["state"], "unconfirmed")
        self.assertEqual(reopened.get(task)["output"], "")
        store.finish(task, {"state": "completed", "message": "已导出", "output": str(self.directory), "process": ["ignored"]})
        row = reopened.records()[0]
        self.assertEqual((row["state"], row["done"], row["total"]), ("completed", 16, 16))
        self.assertEqual((row["phase"], row["message"]), ("写入", "已导出"))
        self.assertNotIn("process", row)
        with self.assertRaises(ValueError):
            resume_request({"kind": "adopt", "path": self.path}, row)
