"""The visible meteor fragment must equal the corresponding whole-selection pixels."""
import unittest

import numpy as np
from meteor_align.stitch_meteor_layer import _resample, blend_signal


class MeteorViewportCropTests(unittest.TestCase):
    def test_base_tile_requires_same_adopted_image_seams_scale_and_bounds(self):
        from meteor_align.meteor_viewport import MeteorBaseTiles
        tiles = MeteorBaseTiles()
        context = (("image",1), b"pto", (("raw",1),), "owners", (1600,1600), b"profile")
        box = (0,0,16,16)
        pixels = np.ones((16,16,4), np.uint16)
        tiles.put(context, box, pixels)
        pixels[:] = 0
        self.assertTrue(tiles.get(context, box).all())
        for index, changed in enumerate((("image",2), b"new", (("new",1),), "new", (3200,3200), b"new")):
            other = list(context)
            other[index] = changed
            self.assertIsNone(tiles.get(tuple(other), box))
        self.assertIsNone(tiles.get(context,(1,0,17,16)))

    def test_soft_boundary_weights_both_alpha_and_light_at_export_pixel_centers(self):
        from meteor_align.target_sky import clip_signal, coordinates
        composition = (b'p f0 w16 h12 v60 S2,10,2,10\n'
                       b'# meteorcraft-render {"bounds":[[2,2],[9,9]],"layers":[],"wrap":false}\n')
        mask = np.zeros((8,8), np.uint8)
        mask[:,4:] = 255
        alpha = np.ones((1,4), np.float32)
        flux = np.full((1,4,3),.25,np.float32)
        a, light = clip_signal(mask, coordinates(composition,(16,16)), np.s_[7:8,6:10], alpha, flux)
        np.testing.assert_allclose(a, [[0,64/255,191/255,1]], atol=1e-6)
        np.testing.assert_allclose(light[:,:,0], a*.25)

    def test_saved_seam_only_follows_same_adopted_image_and_geometry(self):
        from meteor_align.stitch_meteor import detail_record
        base = dict(image_signature=["base", 42, 1], stitch_geometry={"pto": ["pto", 33, 1]})
        preview = dict(base, preview_ownership=["owners", 100, 1], native_size=[200, 200])
        self.assertEqual(detail_record(base, preview), preview)
        self.assertEqual(detail_record(base, dict(preview, image_signature=["other", 42, 1])), base)
        self.assertEqual(detail_record(base, dict(preview, stitch_geometry={})), base)

    def test_clipped_refined_outline_matches_full_linear_composite(self):
        shape = (96, 128)
        chart = dict(kind=0, center=[63.5, 47.5], scale=90, size=[128, 96])
        model = dict(chart=chart, camera=dict(size=[128, 96], focal=90, params=[0]*8,
                     kind="rectilinear", orientation=np.eye(3).tolist()))
        photo = np.full((*shape, 3), 8000, np.uint16)
        photo[44:49, 15:110] = 32000
        polygons = [[[12,41],[112,41],[112,52],[12,52]], [[43,42],[80,42],[80,50],[43,50]]]

        def render(bounds, clip):
            x, y, right, bottom = bounds
            base = np.full((bottom-y, right-x, 4), 18000, np.uint16)
            base[..., 3] = 65535
            result, layer = base.copy(), np.zeros_like(base)
            for polygon in polygons:
                for (ys, xs), alpha, flux in _resample(polygon, photo, model, None, None, False,
                                                       (128, 96), lambda: False, clip=clip):
                    area = np.s_[ys.start-y:ys.stop-y, xs.start-x:xs.stop-x]
                    blend_signal(base[area], result[area], layer[area], alpha, flux, False)
            return result

        box = 39, 37, 83, 49
        whole = render((0, 0, 128, 96), None)
        fragment = render(box, box)
        self.assertGreater(fragment[..., 0].max(), 18000)
        np.testing.assert_array_equal(fragment, whole[37:49, 39:83])
