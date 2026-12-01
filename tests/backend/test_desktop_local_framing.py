"""Use the same camera rays for slider feedback, native pixels and meteor placement."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from meteor_align import desktop_framing as frame
from meteor_align import desktop_stitch as stitch
from meteor_align.stitch_meteor import chart_pixels, chart_rays


class LocalFramingTests(unittest.TestCase):
    def test_periodic_cut_moves_all_longitudes_without_changing_scale_or_alpha(self):
        rgba = np.random.default_rng(42).integers(0, 65536, (80, 160, 4), dtype=np.uint16)
        rgba[..., 3] = 65535
        rgba[:4] = 0
        points = frame.outline(rgba[..., 3])
        for kind in (1, 2, 5):
            raw = (f'p f{kind} w160 h80 v360\ni f0\n'.encode() +
                   b'# meteorcraft-render {"bounds":[[0,4],[159,79]],"layers":[[160,80]],"wrap":true}\n')
            values = dict(frame.DEFAULT, wrap_offset=45.)
            spec = frame.make_spec(raw, (1600, 800), points, values)
            self.assertEqual(frame.unpack(frame.pack(raw, spec)), (raw, spec))
            self.assertEqual(spec['native'], [1600, 800])
            maps = frame.maps(spec, (160, 80), (0, 0, 160, 80), (160, 80))
            shifted = frame.remap(frame.premultiplied(rgba), *maps, rgba.dtype, wrap=True)
            np.testing.assert_array_equal(shifted, np.roll(rgba, -20, axis=1))
        with self.assertRaisesRegex(ValueError, '展开起点'):
            frame.make_spec(self.composition(5), (2800, 1600), points, values)

    def composition(self, kind):
        return (f'p f{kind} w640 h350 v100 S40,600,20,340\ni f0\n'.encode()+
                b'# meteorcraft-render {"bounds":[[50,30],[590,330]],"layers":[[520,300]],"wrap":false}\n')

    def test_all_local_projections_forward_inverse_and_native_rounding(self):
        points = np.array([[70,40],[480,50],[500,280],[80,270],[140,100],[350,200]])
        values = dict(frame.DEFAULT,yaw=9.,pitch=-3.,roll=4.,rotation=-13.,vertical=2.,left=5.,zoom=.92)
        for kind in (0,1,2,4,5,6):
            with self.subTest(projection=kind):
                raw = self.composition(kind)
                spec = frame.make_spec(raw,(2800,1600),points,values)
                self.assertEqual(frame.unpack(frame.pack(raw,spec)),(raw,spec))
                target = spec["target"]
                rays = chart_rays(points,spec["base"])
                mapped = chart_pixels(rays,target)
                np.testing.assert_allclose(chart_rays(mapped,target),rays,atol=1e-12)
                size = target["size"]
                x,y = np.rint(mapped[4]).astype(int)
                dims = frame.raw_size(spec,size)
                mx,my = frame.maps(spec,size,(x,y,x+1,y+1),dims)
                expected = chart_pixels(chart_rays([[x,y]],target),spec["base"])[0]
                line,crop,*_ = stitch._composition_parts(raw)
                canvas,offset = stitch._export_canvas(line,crop,dims)
                expected = (expected+[crop[0],crop[2]]+.5-np.array([640,350])/2)*(canvas[0]/640)+np.array(canvas)/2-.5-offset
                np.testing.assert_allclose([mx.item(),my.item()],expected,atol=.001)

    def test_rotation_preserves_opaque_footprint_and_straight_alpha(self):
        raw = self.composition(5)
        pix = np.zeros((320,560,4),np.uint16)
        pix[10:-10,5:-5] = [13000,42000,25000,65535]
        pts = frame.outline(pix[...,3])
        spec = frame.make_spec(raw,(2800,1600),pts,dict(frame.DEFAULT,rotation=23.))
        target = spec["target"]
        xy = chart_pixels(chart_rays(pts,spec["base"]),target)
        self.assertTrue((xy>=0).all() and (xy<target["size"]).all())
        w,h = target["size"]
        mx,my = frame.maps(spec,(w,h),(0,0,w,h),(560,320),native_canvas=False)
        out = frame.resample(pix,mx,my)
        edge = (out[...,3]>0)&(out[...,3]<65535)
        self.assertTrue(edge.any() and (out[...,3]==0).any())
        np.testing.assert_allclose(out[edge,1],42000,atol=1)
        tiled = frame.sample_windows(lambda box:pix[box[1]:box[3],box[0]:box[2]],(560,320),mx,my,lambda:False,False)
        np.testing.assert_array_equal(out,tiled)
