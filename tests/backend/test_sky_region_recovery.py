"""A candidate region can narrow star search but cannot validate a model."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import tifffile

from meteor_align import analysis_cache, sky_region, sky_segment
from meteor_align.batch_solver import run_batch_job
from meteor_align.catalog_solver import CatalogSolver, validate_settings
from meteor_align.project import signature


class SearchOnlySolver(CatalogSolver):
    """Exercise the production solve gates with a small synthetic catalogue."""

    def __init__(self, settings, progress, cancelled):
        self.settings = settings
        self.progress = progress
        self.cancelled = cancelled
        coords = [(ra % 360, dec) for ra in range(-8, 9, 2) for dec in range(-8, 9, 2)]
        self.catalog = np.zeros((len(coords), 6))
        self.catalog[:, 0] = np.arange(len(coords))
        self.catalog[:, 1:3] = coords

    def locate(self, image):
        return [0, 0], np.array([[.5, 0, 160], [0, .5, 190], [0, 0, 1.]])


class SkyRegionRecoveryTests(TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[2]
        cache = Path(os.environ.get("METEORCRAFT_TEST_CACHE_ROOT", root / ".cache" / "sky-recovery"))
        cache.mkdir(parents=True, exist_ok=True)
        temp = TemporaryDirectory(dir=cache, prefix="sky-recovery-")
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.photo = self.folder / "input.tif"
        tifffile.imwrite(self.photo, np.zeros((320, 320, 3), np.uint16), photometric="rgb")
        self.probability = np.zeros((320, 320), dtype=np.float32)
        self.probability[:55, 25:290] = .35
        self.probability[10:20, 60:70] = .96
        self.probability[51:100, 140:178] = .35
        self.probability[200:245, 10:95] = .70
        self.source = {"id": "frame", "path": str(self.photo), "content_role": "mixed"}

    def test_cache_permission_error_preserves_computed_probability(self):
        with patch.object(analysis_cache, "get", return_value=None), \
                patch.object(analysis_cache, "location", return_value=self.folder / "optional.npz"), \
                patch.object(analysis_cache, "cache_write", side_effect=PermissionError("restricted")), \
                patch.object(sky_segment, "_segment_probability", return_value=self.probability), \
                self.assertLogs(analysis_cache.__name__, "WARNING"):
            self.assertIs(sky_segment.segment_probability(self.photo), self.probability)

    def test_candidate_is_top_connected_eroded_and_bound(self):
        with patch.object(sky_region, "segment_probability", return_value=self.probability):
            with self.assertRaisesRegex(ValueError, "不足 2%"):
                sky_region.make_sky_region(self.photo)
            mask, record = sky_region.make_sky_region(self.photo, allow_recovery=True)
            self.assertEqual(record["method"], sky_region.RECOVERY_METHOD)
            self.assertEqual(record["threshold"], .30)
            self.assertEqual(record["source_signature"], signature(self.photo))
            self.assertEqual(mask[20, 100], 1)
            self.assertEqual(mask[54, 100], 0)
            self.assertEqual(mask[220, 50], 0)
            source = {**self.source, "astrometry": {"sky_region": record}}
            np.testing.assert_array_equal(sky_region.calibration_region(source), mask)
            self.assertEqual(mask[80, 155], 1)  # A connected low-confidence mountain/building.
            permitted = sky_region.rendering_region(source)
            self.assertEqual(permitted[80, 155], 0)
            self.assertEqual(permitted[14, 64], 1)
            self.assertEqual(record["renderable_sky_fraction"], permitted.mean())
            self.assertEqual(record["render_threshold"], .95)
            self.assertEqual(record["render_erosion_cells"], 2)

            for key, value in (("mask_sha256", "bad"), ("source_signature", ["old", 1, 2]),
                               ("threshold", .25), ("model_sha256", "old")):
                with self.subTest(key=key):
                    stale = {**source, "astrometry": {"sky_region": {**record, key: value}}}
                    with self.assertRaisesRegex(ValueError, "不一致"):
                        sky_region.rendering_region(stale)

    def test_same_strict_area_cannot_reuse_different_permitted_pixels(self):
        shifted = self.probability.copy()
        shifted[10:20, 60:70] = .35
        shifted[10:20, 90:100] = .96
        with patch.object(sky_region, "segment_probability", return_value=self.probability):
            _, original = sky_region.make_sky_region(self.photo, allow_recovery=True)
        with patch.object(sky_region, "segment_probability", return_value=shifted):
            _, current = sky_region.make_sky_region(self.photo, allow_recovery=True)
            self.assertEqual(current["mask_sha256"], original["mask_sha256"])
            self.assertEqual(current["renderable_sky_fraction"], original["renderable_sky_fraction"])
            self.assertNotEqual(current["render_mask_sha256"], original["render_mask_sha256"])
            source = {**self.source, "astrometry": {"sky_region": original}}
            for rebuild in (sky_region.calibration_region, sky_region.rendering_region):
                with self.assertRaisesRegex(ValueError, "不一致"):
                    rebuild(source)

    def test_legacy_strict_mask_and_manual_priority(self):
        self.probability[:55, 25:290] = .97
        with patch.object(sky_region, "segment_probability", return_value=self.probability) as segment:
            strict, record = sky_region.make_sky_region(self.photo)
            with_recovery, current = sky_region.make_sky_region(self.photo, allow_recovery=True)
            np.testing.assert_array_equal(strict, with_recovery)
            self.assertEqual(record, current)
            self.assertNotIn("method", current)
            np.testing.assert_array_equal(strict, sky_region.rendering_region(
                {**self.source, "astrometry": {"sky_region": record}}))

            region = {"source_signature": signature(self.photo),
                      "polygon_px": [[0, 0], [319, 0], [319, 80], [0, 80]]}
            segment.reset_mock()
            _, manual = sky_region.make_sky_region(self.photo, region, allow_recovery=True)
            self.assertEqual(manual["method"], "manual_polygon_v1")
            with self.assertRaisesRegex(ValueError, "人工天空区域与原图不一致"):
                sky_region.make_sky_region(self.photo, {**region, "source_signature": ["old"]},
                                           allow_recovery=True)
            segment.assert_not_called()

    def test_reuse_validates_bound_candidate_before_reporting_success(self):
        with patch.object(sky_region, "segment_probability", return_value=self.probability):
            _, region = sky_region.make_sky_region(self.photo, allow_recovery=True)
            model = {"image_signature": signature(self.photo), "sky_region": region}
            report, results, _ = self._run([{**self.source, "astrometry": model}], "valid-reuse")
            self.assertEqual(report["status"], "completed")
            self.assertEqual(results[0][2]["status"], "reused")
            self.assertIs(results[0][1], model)
            self.assertIn("可信范围仅占", results[0][2]["reason"])
            invalid_model = {**model, "sky_region": {**region, "mask_sha256": "invalid"}}
            report, results, _ = self._run([{**self.source, "astrometry": invalid_model}], "invalid-reuse")
            self.assertEqual(report["status"], "completed_with_failures")
            self.assertEqual(results[0][2]["status"], "failed")
            self.assertIsNone(results[0][1])

    def test_no_top_sky_rejected_and_non_sky_roles_not_searched(self):
        self.probability[:55] = .05
        with patch.object(sky_region, "segment_probability", return_value=self.probability) as segment:
            with self.assertRaisesRegex(ValueError, "不足 2%"):
                sky_region.make_sky_region(self.photo, allow_recovery=True)
            segment.reset_mock()
            report, results, project = self._run(
                [{**self.source, "content_role": "ground", "sky_edge_exclusion_required": True},
                 {**self.source, "id": "unknown", "content_role": "unclassified"}], "no-sky")
            self.assertEqual(report["status"], "completed")
            self.assertEqual(results, [])
            segment.assert_not_called()
            self.assertTrue(all("astrometry" not in source for source in project["sources"]))

    def test_candidate_does_not_publish_without_real_stellar_evidence(self):
        wrong_points = np.array([(x, y) for x in range(40, 275, 22) for y in (18, 27, 36, 45)])
        with patch.object(sky_region, "segment_probability", return_value=self.probability):
            for name, candidate, reason in (("empty", None, "未饱和星点不足"),
                                            ("wrong-stars", wrong_points, "可靠星表对应不足")):
                with self.subTest(name=name):
                    if candidate is None:
                        report, results, project = self._run([self.source.copy()], name)
                    else:
                        with patch("meteor_align.centroids.processed_star_points", return_value=candidate):
                            report, results, project = self._run([self.source.copy()], name)
                    evidence = report["sky_region_candidates"]["frame"]
                    self.assertEqual(evidence["method"], sky_region.RECOVERY_METHOD)
                    self.assertEqual(results[0][2]["status"], "failed")
                    self.assertIn(reason, results[0][2]["reason"])
                    self.assertIsNone(results[0][1])
                    self.assertNotIn("astrometry", project["sources"][0])
                    persisted = json.loads((self.folder / name / "solve-result.json").read_text(encoding="utf-8"))
                    self.assertEqual(persisted["sky_region_candidates"]["frame"], evidence)
                    self.assertFalse(list((self.folder / name).glob("*_candidate.json")))

    def _run(self, sources, name):
        results = []
        project = {"sources": sources}
        settings = validate_settings({"ra_deg": 0, "dec_deg": 0, "search_radius_deg": 15, "date": "2024-08-12",
                                      "focal_mm": 35, "sensor_width_mm": 36, "centroid_method": "processed_tiff"})
        with patch.object(analysis_cache, "get", return_value=None), patch.object(analysis_cache, "put"):
            report = run_batch_job(project, settings, self.folder / name,
                                   lambda *result: results.append(result), lambda _: None,
                                   lambda: False, SearchOnlySolver)
        return report, results, project
