"""Verify adopted base star fields can be rebuilt and safely reused."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from meteor_align import stitch_meteor, storage
from meteor_align.project import signature


class StitchFieldReuseTests(unittest.TestCase):
    def test_disk_hit_bad_record_and_changed_dependencies(self):
        root = Path(os.environ.get('METEORCRAFT_TEST_CACHE_ROOT', '.cache/meteor-stitch-tests')).resolve()
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as folder:
            folder = Path(folder)
            pto, original, image, executable = (folder / name for name in ('a.pto', 'in.tif', 'out.tif', 'trafo'))
            original.write_bytes(b'raw')
            image.write_bytes(b'base')
            executable.write_bytes(b'tool')
            pto.write_bytes(b'p f0 w200 h150 v90\ni n"in.tif"\n'
                            b'# meteorcraft-render {"bounds":[[0,0],[200,150]],"layers":[[200,150]],"wrap":false}\n')
            chart = dict(kind=0, center=[99.5, 74.5], scale=100., size=[200, 150])
            deps = [signature(path) for path in (pto, original)]
            record = dict(image=str(image), image_signature=signature(image), size=chart['size'])

            def measure(record, chart, pto, deps, cancelled, progress):
                anchors = {3: dict(frame=original.name, original=[8., 12.], canvas=[82., 71.])}
                frames = dict(pto=pto, origin=np.zeros(2), paths=[original], centers=np.array([[100., 75.]]),
                              scanned={0})
                return chart, np.eye(3), np.zeros((6, 2)), np.ones((12, 2)), np.arange(8), anchors, frames, deps

            with (patch.dict(os.environ, METEOR_CACHE_ROOT=str(folder / 'cache'),
                             METEOR_CONFIG_HOME=str(folder / 'config')),
                  patch.object(stitch_meteor, 'geometry', return_value=(chart, pto, deps)),
                  patch.object(stitch_meteor, 'tool', return_value=executable),
                  patch.object(stitch_meteor, 'engine', return_value=SimpleNamespace(star_table=[0] * 40)),
                  patch.object(stitch_meteor, '_measure_field', side_effect=measure) as cold):
                def prepare():
                    return stitch_meteor.prepare(record, lambda: False, lambda _: None)

                first = prepare()
                self.assertEqual(cold.call_count, 1)
                [saved] = storage.cache_dir('meteor-stitch-fields').glob('*.json')
                first[5].clear()
                first[6]['scanned'].clear()
                second = prepare()
                self.assertEqual(cold.call_count, 1)
                self.assertEqual(second[6]['scanned'], {0})
                self.assertEqual(second[5][3]['canvas'], [82., 71.])
                np.testing.assert_array_equal(second[4], np.arange(8))

                invalid = json.loads(saved.read_text(encoding='utf-8'))
                invalid['orientation'] = [1, 2, 3]
                saved.write_text(json.dumps(invalid), encoding='utf-8')
                prepare()
                self.assertEqual(cold.call_count, 2)
                prepare()
                self.assertEqual(cold.call_count, 2)

                original.write_bytes(b'changed raw')
                deps[1] = signature(original)
                prepare()
                self.assertEqual(cold.call_count, 3)
                self.assertEqual(len(storage.cleanup_plan('cache', all_files=True)), 2)
                executable.write_bytes(b'changed tool')
                with patch.object(storage, 'cache_write', side_effect=storage.CacheSpaceError('quota')):
                    np.testing.assert_array_equal(prepare()[1], np.eye(3))
                self.assertEqual(cold.call_count, 4)
                self.assertEqual(len(storage.cleanup_plan('cache', all_files=True)), 2)
