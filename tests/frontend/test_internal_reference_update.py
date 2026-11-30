"""Publishing a new internal base must preserve review evidence across failures."""
from copy import deepcopy
from threading import RLock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from meteorcraft_ui.application import reference_actions as actions
from meteor_align.stitch_meteor import check_migrated_sources


class InternalReferenceUpdateTests(unittest.TestCase):
    def setUp(self):
        def base(name):
            return dict(flavor="desktop_stitch", image=name, image_signature=[name, 1, 1],
                        stitch_geometry={"pto": [name + ".pto", 1, 1], "sources": [["raw", 1, 1]]})

        self.old, self.new = base("old"), base("new")
        self.rows = [dict(id=name, usage="meteor", path=name, binding=[0, [name, 1, 1], self.new["image_signature"]],
                          stitch_alignment={"candidates": [{"decision": decision}]})
                     for name, decision in (("one", "accepted"), ("two", "rejected"))]
        project = {"reference": "old", "sources": self.rows,
                   actions.META: {actions.FIELD: self.old, "stitch_preview": self.new}}
        self.active = SimpleNamespace(original=deepcopy(project), loaded=deepcopy(project),
                                      export_settings={}, changed=Mock())
        self.captured = (object(), None, deepcopy(project))
        self.session = SimpleNamespace(_mutex=RLock(), _backend=Mock())
        self.missing = set()
        def signed(path):
            if path in self.missing:
                raise FileNotFoundError(path)
            return [path, 1, 1]
        self.session._backend.signature.side_effect = signed

    def publish(self, rows):
        with patch.object(actions, "_check_current", return_value=self.active):
            actions.apply_internal_update(self.session, self.captured, self.new, rows)

    def test_missing_old_image_and_all_rejected_failed_frame(self):
        self.missing.add("old")
        self.publish([self.rows[0], dict(self.rows[1],stitch_migration_error="待核对")])
        check_migrated_sources(self.active.loaded)
        self.assertEqual(self.active.loaded["reference"],"new")
        self.assertEqual(self.active.loaded["sources"][1]["stitch_alignment"],self.rows[1]["stitch_alignment"])

    def test_missing_new_dependencies_block_publication(self):
        for path in ("new","new.pto","raw","one"):
            self.missing = {"old",path}
            with self.subTest(path=path), self.assertRaises(actions.ProjectError):
                self.publish(self.rows)
            self.assertEqual(self.active.loaded["reference"],"old")

    def test_all_failed_keeps_both_documents_and_their_reviews(self):
        with self.assertRaisesRegex(actions.ProjectError, "已保留原底图"):
            self.publish([dict(row, stitch_migration_error="定位失败") for row in self.rows])
        self.assertEqual(self.active.original, self.captured[2])
        self.assertEqual(self.active.loaded, self.captured[2])
        self.active.changed.assert_not_called()

    def test_partial_failure_keeps_decisions_and_blocks_incomplete_group(self):
        self.active.original["sources"][0]["path"] = "relative/original"
        self.publish([dict(self.rows[0], stitch_migration_error="定位失败"), self.rows[1]])
        self.assertEqual(self.active.original["sources"][0]["path"], "relative/original")
        for project in (self.active.original, self.active.loaded):
            self.assertEqual(project["reference"], "new")
            for old, new in zip(self.rows, project["sources"]):
                self.assertEqual(old["stitch_alignment"], new["stitch_alignment"])
            with self.assertRaisesRegex(ValueError, "one"):
                check_migrated_sources(project)
