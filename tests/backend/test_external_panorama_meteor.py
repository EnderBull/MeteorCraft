"""Projection discovery, independent source verification and external chart reuse."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import tifffile

from meteor_align import external_panorama as panorama
from meteor_align.project import signature
from meteor_align.stitch_meteor import chart_pixels, forward
from meteor_align.stitch_stars import camera_rays, external_peaks


def stars_on_canvas(size, pixels, magnitude):
    w, h = size
    data = np.full((h, w, 4), 1400, np.uint16)
    data[..., 3] = 65535
    y, x = np.mgrid[-3:4, -3:4]
    for (cx, cy), mag in zip(pixels, magnitude):
        if not (5 < cx < w - 5 and 5 < cy < h - 5):
            continue
        ix, iy = np.rint([cx, cy]).astype(int)
        amplitude = 55000 * 10**(-.18 * mag)
        spot = amplitude * np.exp(-((ix + x - cx)**2 + (iy + y - cy)**2) / 1.7)
        patch = data[iy-3:iy+4, ix-3:ix+4, :3]
        np.maximum(patch, (1400 + spot[..., None]).astype(np.uint16), out=patch)
    # Even an exceptionally bright feature under zero alpha is never a star.
    data[:20, :, 3] = 0
    data[8:11, w//2:w//2+3, :3] = 65535
    return data


class ExternalPanoramaMeteorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(307)
        cls.photo = dict(kind="equidistant", size=[920, 660], focal=460,
                         params=[0.] * 8, orientation=Rotation.from_euler("zyx", [42, 12, 8], degrees=True).as_matrix().tolist())
        cls.points = rng.uniform([20, 20], [900, 640], (150, 2))
        rays = camera_rays(cls.points, np.asarray(cls.photo["size"]), cls.photo["kind"],
                           cls.photo["focal"], np.zeros(8))
        cls.world = rays @ cls.photo["orientation"]
        cls.hip = np.arange(11001, 11001 + len(rays))
        cls.mag = rng.uniform(1., 4.4, len(rays))
        table = np.column_stack((np.zeros((len(rays), 2)), cls.world, cls.mag))
        cls.catalog = SimpleNamespace(star_table=table, star_catalog_IDs=cls.hip)
        cls.seeds = np.flatnonzero(cls.hip % 4 != 0)[:8]

    def make_record(self, folder, kind):
        size = [960, 960] if kind == 4 else [1100, 660]
        chart = dict(kind=kind, scale=640 if kind == 4 else 410,
                     center=[size[0] / 2 + 24, size[1] / 2 - 17], size=size,
                     pose=(Rotation.from_euler("yx", [9, -5], degrees=True).as_matrix() @ self.photo["orientation"]).tolist())
        target = chart_pixels(self.world, chart)
        path = Path(folder) / f"panorama-{kind}.tif"
        tifffile.imwrite(path, stars_on_canvas(size, target, self.mag), photometric="rgb", extrasamples="unassalpha")
        return dict(flavor="external", size=size, image=str(path), image_signature=signature(path)), target

    def solve(self, record, photo=None, points=None):
        solved = (photo or self.photo, self.points if points is None else points, self.seeds)
        with patch.object(panorama, "engine", return_value=self.catalog), patch.object(panorama, "solve_photo", return_value=solved):
            return panorama.solve("source-frame.tif", record, lambda: False, lambda _: None)

    def test_identifies_projection_and_measures_independent_stars(self):
        with TemporaryDirectory() as folder:
            for kind in (4, 2, 5, 1, 0, 6):
                with self.subTest(projection=kind):
                    record, expected = self.make_record(folder, kind)
                    model, quality, chart = self.solve(record)
                    self.assertEqual(chart["kind"], kind)
                    self.assertGreaterEqual(quality["holdout_stars"], 12)
                    self.assertLess(quality["holdout_p95_px"], .45)
                    actual = forward(self.points, model)
                    np.testing.assert_allclose(actual, expected, atol=.45)
                    hip = {s["hip"] for s in model["holdout"]}
                    self.assertFalse(hip.intersection(s["hip"] for s in model["original_pairs"]))
                    self.assertFalse(hip.intersection(model["seed_hip"]))
                    peaks, _ = external_peaks(record["image"], lambda: False)
                    excluded = set(chart["fit_peak_indices"])
                    for star in model["holdout"]:
                        i = np.argmin(np.linalg.norm(peaks - star["target"], axis=1))
                        self.assertNotIn(i, excluded)
                    self.assertTrue((peaks[:, 1] > 19).all())

    def test_new_frame_reuses_saved_chart_and_verifies_its_own_stars(self):
        with TemporaryDirectory() as folder:
            record, _ = self.make_record(folder, 4)
            _, _, chart = self.solve(record)
            record["external_chart"] = json.loads(json.dumps(chart))
            with patch.object(panorama, "discover", side_effect=AssertionError("chart was refit")):
                roll = Rotation.from_euler("z", 6, degrees=True).as_matrix()
                second_photo = {**self.photo, "orientation": (roll.T @ self.photo["orientation"]).tolist()}
                center = (np.asarray(self.photo["size"]) - 1) / 2
                second_points = (self.points - center) @ roll[:2, :2] + center
                sample = np.arange(len(self.points)) % 3 != 0
                _, quality, reused = self.solve(record, photo=second_photo, points=second_points[sample])
                self.assertEqual(reused, chart)
                self.assertGreaterEqual(quality["holdout_stars"], 6)
                # The opposite celestial hemisphere has no matching star field.
                other = dict(self.photo, orientation=(-np.asarray(self.photo["orientation"])).tolist())
                with self.assertRaisesRegex(ValueError, "共同星点不足|核对未通过"):
                    self.solve(record, photo=other)

    def test_dense_unrelated_target_peaks_fail_independent_verification(self):
        with TemporaryDirectory() as folder:
            record, _ = self.make_record(folder, 4)
            _, _, chart = self.solve(record)
            rng = np.random.default_rng(44)
            random_peaks = rng.uniform([100, 100], [860, 860], (2500, 2))
            order = np.arange(len(self.points))
            with self.assertRaisesRegex(ValueError, "共同星点不足|核对未通过"):
                panorama.verify_frame(self.photo, self.points, self.seeds, chart, random_peaks,
                                      self.world, self.mag, self.hip, order, order)

    def test_blank_target_and_invalid_saved_models_are_rejected(self):
        with TemporaryDirectory() as folder:
            record, _ = self.make_record(folder, 2)
            _, _, chart = self.solve(record)
            for changed in (dict(kind=99), dict(image_signature=["other"]),
                            dict(verification={}), dict(fit_peak_indices=[-1]),
                            dict(verification={**chart["verification"], "training_stars": float("nan")}), dict(scale=-3), dict(pose=np.zeros((3, 3)).tolist())):
                self.assertIsNone(panorama.verified_chart({**record, "external_chart": {**chart, **changed}}))
            image = Path(record["image"])
            tifffile.imwrite(image, np.zeros((660, 1100, 3), np.uint8), photometric="rgb")
            record["image_signature"] = signature(image)
            with self.assertRaisesRegex(ValueError, "星点不足"):
                self.solve(record)
