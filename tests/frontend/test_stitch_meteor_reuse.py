"""Verify the application only recomputes pending or stale meteor positions."""

import os
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from meteor_align import groups, project as project_files, stitch_meteor
from meteorcraft_ui.application import relative_tools


class StitchMeteorReuseTests(unittest.TestCase):
    def test_new_detection_keeps_saved_manual_band_and_distinct_crossing(self):
        manual = [[20, 7], [100, 7], [100, 13], [20, 13]]
        duplicate = [[23, 8], [99, 8], [99, 12], [23, 12]]
        crossing = [[59, 0], [62, 0], [62, 55], [59, 55]]
        found = [dict(id='candidate-1', source=duplicate), dict(id='candidate-2', source=crossing)]
        source = dict(path='frame.tif', polygons=[manual], manual_selection_signature=['frame.tif', 1, 2])
        with (patch.object(stitch_meteor, 'locate_candidates', return_value=found),
              patch.object(stitch_meteor, 'forward', side_effect=lambda points, _: points)):
            result = relative_tools._detect_for_stitch(source, {}, 'base.tif', lambda: False,
                                                      lambda _: ['frame.tif', 1, 2])
            self.assertEqual([item['id'] for item in result], ['candidate-2', 'manual:0'])
            self.assertEqual(result[1]['source'], manual)
            self.assertEqual(result[1]['decision'], 'pending')
            stale = relative_tools._detect_for_stitch(source, {}, 'base.tif', lambda: False,
                                                     lambda _: ['frame.tif', 1, 3])
            self.assertEqual(stale, found)

    def test_confirmations_and_edits_survive_another_photo_being_added_or_changed(self):
        root = Path(os.environ.get('METEORCRAFT_TEST_CACHE_ROOT', '.cache/meteor-stitch-tests')).resolve()
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as folder:
            folder = Path(folder)
            pto, original, image, first, second = (folder / name for name in ('a.pto', 'in.tif', 'out.tif', '1.tif', '2.tif'))
            for path in (pto, original, image, first, second):
                path.write_bytes(b'fixture')
            chart = dict(kind=0, center=[99.5, 74.5], scale=100., size=[200, 150])
            deps = [project_files.signature(path) for path in (pto, original)]
            record = dict(flavor='desktop_stitch', image=str(image), image_signature=project_files.signature(image))
            identity = stitch_meteor.base_identity(record, chart, deps.copy())
            polygon = [[1, 1], [2, 1], [2, 2]]
            candidate = dict(id='c', source=polygon, outline=[[1, 1], [3, 1], [2, 2]], decision='accepted')
            reviewed = dict(id='first', path=str(first), binding=project_files.binding(first, image),
                            calibration={'mode': 'stitch_spherical'},
                            stitch_alignment=dict(chart=chart, geometry_signature=deps[0], base_identity=identity,
                                                  candidates=[candidate]))
            pending = dict(id='second', path=str(second))
            project = dict(reference=str(image), meteorcraft_ui={'selected_reference': record}, sources=[reviewed])
            backend = SimpleNamespace(project=project_files, groups=groups, enabled=lambda *_: True)
            session = SimpleNamespace(_backend=backend)

            def solve(*args):
                return {'chart': chart}, {'holdout_stars': 5, 'holdout_p95_px': .5}

            with (patch.object(relative_tools, 'RelativeBackend', return_value=backend),
                  patch.object(stitch_meteor, 'geometry', side_effect=lambda _: (chart, pto, deps.copy())),
                  patch.object(stitch_meteor, 'prepare', return_value=object()) as prepare,
                  patch.object(stitch_meteor, 'solve', side_effect=solve) as align,
                  patch.object(stitch_meteor, 'locate_candidates', return_value=[]) as detect):
                processed = []
                def run(project):
                    processed.clear()
                    return relative_tools.solve(session, (None, None, project), None, lambda: False,
                                                processed_ids=processed)

                updated, signatures, _ = run(project)
                self.assertEqual(updated['sources'][0], reviewed)
                self.assertIn(str(first), signatures)
                prepare.assert_not_called()
                self.assertEqual(processed, [])

                manual_project = deepcopy(project)
                manual_source = manual_project["sources"][0]
                manual_source["calibration"]["mode"] = "stitch_manual"
                del manual_source["stitch_alignment"]["candidates"]
                completed, _, _ = run(manual_project)
                self.assertEqual(processed, ["first"])
                self.assertEqual(completed["sources"][0]["stitch_alignment"]["candidates"], [])
                prepare.assert_not_called()
                align.assert_not_called()
                detect.assert_called_once()
                detect.reset_mock()

                project['sources'].append(pending)
                updated, _, _ = run(project)
                self.assertEqual(updated['sources'][0], reviewed)
                self.assertEqual(align.call_args.args[0], str(second))
                self.assertEqual(processed, ['second'])
                self.assertEqual((prepare.call_count, align.call_count, detect.call_count), (1, 1, 1))

                updated['sources'][1]['calibration'] = {'mode': 'stitch_manual'}
                status = run(updated)[2]
                self.assertIn('人工', status[1][1])
                self.assertEqual(processed, [])
                self.assertEqual((prepare.call_count, align.call_count, detect.call_count), (1, 1, 1))

                first.write_bytes(b'changed meteor')
                changed, _, _ = run(updated)
                self.assertNotEqual(changed['sources'][0]['binding'], reviewed['binding'])
                self.assertEqual(changed['sources'][1], updated['sources'][1])
                self.assertEqual((prepare.call_count, align.call_count, detect.call_count), (2, 2, 2))

                original.write_bytes(b'changed original')
                deps[1] = project_files.signature(original)
                run(changed)
                self.assertEqual(processed, ['first', 'second'])
                self.assertEqual((prepare.call_count, align.call_count, detect.call_count), (3, 4, 4))
