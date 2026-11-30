"""Validate task history metadata and rejection of retired checkpoints."""

import unittest

import test_preparation_session
from meteorcraft_ui.application.tasks import TaskStore
from meteorcraft_ui.backend.tasks import resume_request


class TaskRecoveryTest(unittest.TestCase):
    setUp = test_preparation_session.PreparationSessionTest.setUp
    _open = test_preparation_session.PreparationSessionTest._open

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
