"""Verify intake reevaluation and persistence with small TIFFs and injected catalog outcomes."""

from unittest import TestCase
from unittest.mock import patch

from tests.frontend.package_fixture import read_project
import test_preparation_session


class IntakeEvidenceTest(TestCase):
    setUp = test_preparation_session.PreparationSessionTest.setUp
    _photo = test_preparation_session.PreparationSessionTest._photo
    _open = test_preparation_session.PreparationSessionTest._open
    _model = test_preparation_session.PreparationSessionTest._model
    settings = {"focal_mm": 35, "sensor_width_mm": 36, "date": "2025-12-18"}

    def _classify(self, source):
        return {"image_signature": self.backend.project.signature(source["path"]),
                "reason": "初筛不确定", "suggested_role": "unclassified", "star_candidates": 5,
                "method": "skyseg-and-stars-v3", "requires_review": source["id"] == "transparent",
                "segmentation": {"sky_fraction": .98, "ground_fraction": .001, "uncertain_fraction": .019}}

    def _run(self, cancelled=None):
        request = self.session.create_processing_request("classify")
        result = self.session.run_processing_request(request, cancelled=cancelled)
        return self.session.apply_processing_result(request, result)

    def test_success_persists_bound_model_and_retains_manual_or_review_roles(self):
        target = self._photo("target")
        manual = self._photo("manual", content_role="unclassified", role_confirmed_by="user")
        transparent = self._photo("transparent")
        self._open(target, manual, transparent, catalog_solver_settings=self.settings)

        def solve(path, stem):
            return self._model(target, stem.with_suffix(".json"),
                               validation={"p95_px": 2., "max_px": 5., "fit": 41, "heldout": 17,
                                           "coverage_fraction": .5}), None

        with patch.object(self.backend.classifier, "classification_for", side_effect=self._classify), patch.object(
            self.backend.catalog, "CatalogSolver",
        ) as factory:
            factory.return_value.solve.side_effect = solve
            self.assertEqual(self._run()["counts"], {"classified": 1, "review": 2})
            factory.return_value.solve.assert_called_once()
            self.assertTrue(factory.call_args.args[0]["blind_enabled"])
            self.assertFalse(factory.call_args.args[0]["hint_search_enabled"])
        self.session.save()
        self.session.close()
        self.session.open(self.path)
        result = self.session.project["sources"]
        self.assertEqual(result[0]["role_confirmed_by"], "automatic_star_validation")
        self.assertEqual(result[0]["content_role"], "sky")
        self.backend._check_model(result[0], result[0]["astrometry"])
        self.assertEqual(result[0]["last_catalog_solve"]["status"], "solved")
        self.assertEqual([row.get("content_role", "unclassified") for row in result[1:]], ["unclassified", "unclassified"])
        self.assertEqual(result[1]["role_confirmed_by"], "user")

    def test_missing_settings_and_cancelled_attempt_remain_unconfirmed_and_retryable(self):
        target = self._photo("target")
        self._open(target)
        with patch.object(self.backend.classifier, "classification_for", side_effect=self._classify), patch.object(
            self.backend.catalog, "CatalogSolver",
        ) as factory:
            self.assertEqual(self._run()["counts"], {"review": 1})
            factory.assert_not_called()
            request = self.session.create_processing_request("classify", settings=self.settings)
            stopped = False

            def solve(path, stem):
                nonlocal stopped
                stopped = True
                raise InterruptedError("停止")

            factory.return_value.solve.side_effect = solve
            result = self.session.run_processing_request(request, cancelled=lambda: stopped)
            self.assertEqual(result["state"], "cancelled")
            self.assertNotIn("target", result["_source_patches"])
            self.assertNotIn("intake_catalog_failures", self.session.project["sources"][0]["classification_suggestion"])

    def test_failed_accuracy_persisted_and_same_inputs_not_retried(self):
        target = self._photo("target")
        self._open(target, catalog_solver_settings=self.settings)

        def solve(path, stem):
            return self._model(target, stem.with_suffix(".json"),
                               validation={"p95_px": 3.1, "max_px": 7., "fit": 41, "heldout": 17,
                                           "coverage_fraction": .5}), None

        with patch.object(self.backend.classifier, "classification_for", side_effect=self._classify), patch.object(
            self.backend.catalog, "CatalogSolver",
        ) as factory:
            factory.return_value.solve.side_effect = solve
            self.assertEqual(self._run()["counts"], {"review": 1})
            self.session.save()
            self.session.close()
            self.session.open(self.path)

            def segmentation_outage(source):
                return {**self._classify(source), "model_error": "分割暂时不可用"}

            with patch.object(self.backend.classifier, "classification_for", side_effect=segmentation_outage):
                self.assertEqual(self._run()["counts"], {"review": 1})
            self.assertEqual(self._run()["counts"], {"review": 1})
            factory.return_value.solve.assert_called_once()
        raw = read_project(self.path)["sources"][0]
        self.assertNotIn("astrometry", raw)
        self.assertNotIn("last_catalog_solve", raw)
        self.assertNotIn("_provisional_sky", raw)
        self.assertIn("保留星未通过", raw["classification_suggestion"]["reason"])


    def test_wide_edge_coverage_rejects_valid_center_fit(self):
        target = self._photo("target")
        self._open(target, catalog_solver_settings={**self.settings, "focal_mm": 14})

        def solve(path, stem):
            return self._model(target, stem.with_suffix(".json"),
                               validation={"p95_px": 2., "max_px": 4., "fit": 41, "heldout": 17,
                                           "coverage_fraction": .5, "edge_expected_quadrants": [0, 1, 2, 3],
                                           "edge_holdout_quadrants": [4, 4, 4, 0]}), None

        with patch.object(self.backend.classifier, "classification_for", side_effect=self._classify), patch.object(
            self.backend.catalog, "CatalogSolver",
        ) as factory:
            factory.return_value.solve.side_effect = solve
            self.assertEqual(self._run()["counts"], {"review": 1})
        row = self.session.project["sources"][0]
        self.assertNotIn("astrometry", row)
        self.assertIn("广角边缘独立保留星覆盖不足", row["classification_suggestion"]["reason"])

    def test_mixed_candidate_requires_strict_sky_mask(self):
        target = self._photo("target")
        self._open(target, catalog_solver_settings=self.settings)

        def mixed(source):
            return {**self._classify(source), "segmentation": {"sky_fraction": .2, "ground_fraction": .7, "uncertain_fraction": .1}}

        with patch.object(self.backend.classifier, "classification_for", side_effect=mixed), patch.object(
            self.backend.region, "make_sky_region", side_effect=ValueError("严格区域不足"),
        ) as mask, patch.object(self.backend.catalog, "CatalogSolver") as factory:
            self.assertEqual(self._run()["counts"], {"review": 1})
            mask.assert_called_once_with(str(self.directory / target["path"]), None, allow_recovery=False)
            factory.assert_not_called()
        row = self.session.project["sources"][0]
        self.assertNotIn("astrometry", row)
        self.assertNotIn("sky_edge_exclusion_required", row)
        self.assertEqual(row.get("content_role", "unclassified"), "unclassified")


    def test_old_bound_model_does_not_replace_fresh_catalog_observations(self):
        target = self._photo("target")
        target["astrometry"] = self._model(
            target, self.directory / "self-reported.json",
            solver_settings=self.backend.catalog.validate_settings({
                **self.settings, "ra_deg": 0, "dec_deg": 0, "search_radius_deg": 5,
            }),
            validation={"p95_px": 1., "max_px": 2., "fit": 41, "heldout": 17, "coverage_fraction": .5},
        )
        self._open(target, catalog_solver_settings=self.settings)
        with patch.object(self.backend.classifier, "classification_for", side_effect=self._classify), patch.object(
            self.backend.catalog, "CatalogSolver",
        ) as factory:
            factory.return_value.solve.side_effect = ValueError("本次没有可靠对应")
            self.assertEqual(self._run()["counts"], {"review": 1})
            factory.return_value.solve.assert_called_once()
        row = self.session.project["sources"][0]
        self.assertEqual(row.get("content_role", "unclassified"), "unclassified")
        self.assertNotIn("last_catalog_solve", row)
        self.assertEqual(row["astrometry"], target["astrometry"])

    def test_star_evidence_without_reliable_segmentation_cannot_classify_sky(self):
        names = ("missing", "model-error", "uncertain", "incomplete")
        sources = [self._photo(name) for name in names]
        self._open(*sources, catalog_solver_settings=self.settings)

        def suggestion(source):
            row = self._classify(source)
            row["star_candidates"] = 190
            if source["id"] == "missing":
                del row["segmentation"]
            elif source["id"] == "model-error":
                row["model_error"] = "分割故障"
            elif source["id"] == "uncertain":
                row["segmentation"] = {"sky_fraction": .8, "ground_fraction": 0., "uncertain_fraction": .2}
            else:
                del row["segmentation"]["ground_fraction"]
            return row

        with patch.object(self.backend.classifier, "classification_for", side_effect=suggestion), patch.object(
            self.backend.catalog, "CatalogSolver",
        ) as factory:
            self.assertEqual(self._run()["counts"], {"review": len(names)})
            factory.assert_not_called()
        self.assertTrue(all(row.get("content_role", "unclassified") == "unclassified"
                            for row in self.session.project["sources"]))
