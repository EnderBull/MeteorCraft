"""Whole-sphere native sampling must not open a gap at the longitude seam."""
import unittest

import numpy as np

from meteor_align.catalog_solver import vectors
from meteor_align.local_framing import FramedCanvas
from meteor_align.panorama_target import canvas_from_payload
from meteor_align.projection_family import CLASSES
from meteor_align.scaled_canvas import ScaledCanvas


class WholeSphereDeliveryTests(unittest.TestCase):
    def chart(self):
        scale=2*np.pi/1000
        return CLASSES['equirectangular']([0,0],[-np.pi+scale/2,-np.pi/2+scale/2],
                                         scale,[1000,500],0,True)

    def test_native_sphere_keeps_full_uniform_cells_and_roundtrips(self):
        canvas = ScaledCanvas(self.chart(), [8000, 4000], pixel_cells=True)
        self.assertEqual(canvas.size,[8000,4000])
        self.assertTrue(canvas.pixel_cells)
        points=np.array([[0,1999.5],[1,1999.5],[7999,1999.5],[3999.5,0],[3999.5,3999]])
        sky=canvas.pixel_to_sky_points(points)
        rays=vectors(sky)
        angle=lambda a,b:np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a,b)),np.dot(a,b)))
        self.assertAlmostEqual(angle(rays[0],rays[1]),.045,places=9)
        self.assertAlmostEqual(angle(rays[0],rays[2]),.045,places=9)
        self.assertAlmostEqual(abs(sky[3,1]),89.9775,places=8)
        self.assertAlmostEqual(abs(sky[4,1]),89.9775,places=8)
        restored=canvas_from_payload(canvas.payload())
        np.testing.assert_allclose(restored.pixel_to_sky_points(points),sky,atol=1e-10)
        np.testing.assert_allclose(restored.sky_to_pixel_points(sky),points,atol=1e-8)

    def test_local_crop_and_zoom_keep_legacy_endpoint_mapping(self):
        for framing in ({}, {'left': 5}, {'zoom': 1.1}):
            canvas = ScaledCanvas(FramedCanvas(self.chart(), framing), [8000, 4000])
            self.assertFalse(canvas.pixel_cells)
            self.assertNotIn('pixel_cells',canvas.payload())
            points=np.array([[0,0],np.array(canvas.size)-1])
            expected=canvas.base.pixel_to_sky_points(points/canvas.ratio)
            np.testing.assert_allclose(canvas.pixel_to_sky_points(points),expected,equal_nan=True)

    def test_legacy_payload_is_unchanged_and_invalid_flag_rejected(self):
        canvas=ScaledCanvas(FramedCanvas(self.chart(),{}),[8008,4000])
        payload=canvas.payload()
        self.assertEqual(canvas_from_payload(payload).payload(),payload)
        with self.assertRaises(ValueError):
            canvas_from_payload(dict(payload,pixel_cells='true'))

if __name__=='__main__':unittest.main()
