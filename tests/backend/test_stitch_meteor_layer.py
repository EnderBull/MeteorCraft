"""Small-sample meteor delivery: untouched sky and normal straight-alpha composition."""
import os
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import ImageCms
from PIL import Image
from io import BytesIO
import tifffile

from meteor_align.project import binding, signature
from meteor_align.stitch_meteor_layer import export
from meteor_align.target_sky import reviewed_mask
from meteor_align import target_sky, formal_meteor_export as formal


class StitchLayerTest(unittest.TestCase):
    def test_confirmed_trail_only_and_exact_composite(self):
        root = Path(os.getenv("METEORCRAFT_TEST_CACHE_ROOT", ".cache/meteor-layer-tests"))
        root.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=root) as folder:
            out = Path(folder).resolve()
            source, target, pto = out/"photo.tif", out/"base.tif", out/"geometry.pto"
            profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
            def write(path, rgb):
                tifffile.imwrite(path,rgb,photometric="rgb",iccprofile=profile)
            base = np.full((64,64,3),18000,np.uint16)
            photo = np.full_like(base,28000)
            photo[30:33,18:46] = 48000
            write(source,photo)
            write(target,base)
            pto.write_text("test",encoding="utf8")
            geometry = signature(pto)
            candidate = dict(source=[[16,28],[47,28],[47,34],[16,34]],decision="rejected")
            chart = dict(size=[64,64],center=[31.5,31.5],scale=40,kind=0)
            camera = dict(size=[64,64],focal=40,params=[0]*8,kind="rectilinear",orientation=np.eye(3).tolist())
            model = dict(chart=chart,camera=camera,geometry_signature=geometry,candidates=[candidate])
            row = dict(id="meteor",usage="meteor",path=str(source),binding=binding(source,target),stitch_alignment=model)
            record = dict(image=str(target),image_signature=signature(target),flavor="desktop_stitch",
                          size=[64,64],stitch_geometry={"pto":geometry})
            project = dict(reference=str(target),sources=[row],meteorcraft_ui=dict(selected_reference=record))
            sky = np.full((64,64), 255, np.uint8)
            sky[:,19:26] = 0
            png = BytesIO()
            Image.fromarray(sky).save(png, format="PNG")
            project["meteorcraft_ui"]["target_sky_mask"] = reviewed_mask(record, png.getvalue())
            with patch("meteor_align.stitch_meteor_layer.geometry",return_value=(chart,pto,[geometry])):
                with self.assertRaisesRegex(ValueError,"至少一个"):
                    export(project,out)
                candidate["decision"]="accepted"
                result=export(project,out)
            layer=tifffile.imread(result/"流星透明层.tif")
            combined=tifffile.imread(result/"流星合成图.tif")
            active=layer[...,3]>0
            self.assertTrue(active[31,32])
            self.assertFalse(active[:,19:26].any())
            self.assertFalse(active[:28].any())
            self.assertFalse(active[35:].any())
            np.testing.assert_array_equal(combined[~active,:3],base[~active])
            alpha=layer[...,3:4].astype(np.float64)/65535
            recomposed=np.rint(base*(1-alpha)+layer[...,:3]*alpha)
            np.testing.assert_array_equal(combined[...,:3],recomposed)

            # Exercise the actual strip writer at the same pixel grid.
            composition = (b'p f0 w64 h64 v60 S0,64,0,64\n' +
                           b'# meteorcraft-render {"bounds":[[0,0],[63,63]],"layers":[],"wrap":false}\n')
            rgba = np.dstack((base, np.full(base.shape[:2],65535,np.uint16)))
            formal_base = out/"formal-base.tif"
            tifffile.imwrite(formal_base,rgba,photometric="rgb",extrasamples="unassalpha",
                             compression="lzw",iccprofile=profile,rowsperstrip=8)
            # JSON round trip checks the reviewed matte travels with the project.
            restored = json.loads(json.dumps(project))
            plan = formal.PairPlan(composition, (64,64), chart, [], [],
                                   [(source, model, [candidate["source"]])], target_sky.load_mask(restored))
            for blocked in (False, True):
                if blocked:
                    plan.sky = np.zeros_like(sky)
                stage = out/f"formal-{blocked}"
                stage.mkdir()
                formal.write_pair(formal_base,plan,{"percent":100},out,stage,lambda _:None,lambda:False)
                np.testing.assert_array_equal(tifffile.imread(stage/"流星合成图.tif"), rgba if blocked else combined)
                np.testing.assert_array_equal(tifffile.imread(stage/"流星透明层.tif"),
                                              np.zeros_like(layer) if blocked else layer)
            restored["meteorcraft_ui"]["selected_reference"]["stitch_geometry"]["pto"][1] += 1
            with self.assertRaisesRegex(ValueError,"这版底图"):
                target_sky.load_mask(restored)

            from meteor_align.stitch_meteor_layer import preview_composite
            from meteor_align.display_color import display_pixels
            with patch("meteor_align.stitch_meteor_layer.geometry",return_value=(chart,pto,[geometry])):
                transparent = preview_composite(project, lambda: False, layer_only=True)
            np.testing.assert_array_equal(transparent, display_pixels(layer, False, profile))
            project["meteorcraft_ui"]["target_sky_mask"] = target_sky.automatic_mask(
                record, np.zeros_like(sky), np.zeros_like(sky))
            occluded = []
            with patch("meteor_align.stitch_meteor_layer.geometry",return_value=(chart,pto,[geometry])):
                preview_composite(project,lambda:False,occluded=occluded)
            self.assertEqual(occluded,["meteor · 流星"])
            self.assertEqual(candidate["decision"],"accepted")


    def test_projection_clips_crossing_and_skips_disjoint(self):
        from meteor_align.stitch_meteor_layer import projected_box
        with patch("meteor_align.stitch_meteor_layer.forward", side_effect=lambda points, _: points):
            size = (64, 64)
            model = {"chart": {"kind": 0}}
            crossing = [[-10, 20], [75, 20], [75, 30], [-10, 30]]
            low, high = projected_box(crossing, model, size)
            self.assertEqual((low[0], high[0]), (0, 64))
            for polygon in (
                [[-20, 12], [-8, 12], [-8, 20], [-20, 20]],
                [[-10, 4], [4, -10], [4, -8], [-8, 4]],
                [[-.5, 10], [-.5, 20], [-5, 20], [-5, 10]],
            ):
                low, high = projected_box(polygon, model, size)
                np.testing.assert_array_equal(low, high)
        for coordinate in (np.nan, -100.0):
            with patch("meteor_align.stitch_meteor_layer.forward",
                       side_effect=lambda points, _: np.full_like(points, coordinate)):
                with self.assertRaisesRegex(ValueError, "投影奇点"):
                    projected_box([[1, 1], [2, 2], [3, 1]], model, size)

        # A stereographic antipode inside the selection may map its entire *boundary* off canvas.
        camera = dict(size=[64,64], focal=40, params=[0]*8, kind="rectilinear",
                      orientation=np.diag([-1,1,-1]).tolist())
        chart = dict(kind=4, scale=20, center=[-720,32], size=[64,64])
        with self.assertRaisesRegex(ValueError, "投影奇点"):
            projected_box([[17,28],[47,28],[47,35],[17,35]], dict(camera=camera,chart=chart), size)

    def test_reframing_rechecks_canvas_without_changing_decisions(self):
        from meteor_align.geometry_migration import _track_candidates
        from meteor_align.stitch_meteor_layer import projected_box
        candidate = dict(source=[[16,28],[47,28],[47,34],[16,34]], decision="accepted")
        model = dict(camera=dict(size=[64,64],focal=40,params=[0]*8,kind="rectilinear",
                                 orientation=np.eye(3).tolist()), candidates=[candidate])
        for center, on_canvas in ((11.5, True), (-25, False), (31.5, True)):
            model["chart"] = dict(size=[64,64], center=[center,31.5], scale=40, kind=0)
            _track_candidates(model, np.ones((64,64), bool))
            low, high = projected_box(candidate["source"], model, (64,64))
            self.assertEqual(bool(np.all(high > low)), on_canvas)
            self.assertEqual(candidate["decision"], "accepted")

    def test_preview_and_formal_export_preserve_only_visible_sky(self):
        from meteor_align.stitch_meteor_layer import preview_composite
        from meteor_align.meteor_viewport import MeteorViewportSource
        from meteor_align.display_color import display_pixels
        with TemporaryDirectory() as folder:
            out = Path(folder).resolve()
            source, target, pto = out/"photo.tif", out/"base.tif", out/"geometry.pto"
            profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
            base = np.full((64,64,4),18000,np.uint16)
            base[...,3] = 65535
            base[:, 3, 3] = 0
            base[:, 4, 3] = 32768
            photo = np.full((64,64,3),10000,np.uint16)
            photo[30:33,17:46] = 50000
            tifffile.imwrite(source, photo, photometric="rgb", iccprofile=profile)
            tifffile.imwrite(target, base, photometric="rgb", extrasamples="unassalpha",
                             compression="lzw", iccprofile=profile, rowsperstrip=8)
            composition = (b'p f0 w64 h64 v60 S0,64,0,64\n'
                           b'# meteorcraft-render {"bounds":[[0,0],[63,63]],"layers":[],"wrap":false}\n')
            pto.write_bytes(composition)
            stamp = signature(pto)
            chart = dict(size=[64,64],center=[11.5,31.5],scale=40,kind=0)
            camera = dict(size=[64,64],focal=40,params=[0]*8,kind="rectilinear",orientation=np.eye(3).tolist())
            cross = dict(id="edge", decision="accepted", source=[[16,28],[47,28],[47,34],[16,34]])
            outside = dict(id="outside", decision="accepted", source=[[2,25],[9,25],[9,32],[2,32]])
            model = dict(chart=chart,camera=camera,geometry_signature=stamp,candidates=[outside,cross])
            row = dict(id="meteor",usage="meteor",path=str(source),binding=binding(source,target),stitch_alignment=model)
            record = dict(image=str(target),image_signature=signature(target),flavor="desktop_stitch",
                          size=[64,64],stitch_geometry={"pto":stamp})
            sky = np.full((64,64), 255, np.uint8)
            sky[:, 7:12] = 0
            mask = target_sky.automatic_mask(record, sky, np.zeros_like(sky))
            project = dict(reference=str(target),sources=[row],
                           meteorcraft_ui=dict(selected_reference=record,target_sky_mask=mask))
            sliver = dict(id="sliver", decision="accepted",
                          source=[[5,27],[19.51,27],[19.51,34],[5,34]])
            dark = dict(id="dark-edge", decision="accepted",
                        source=[[5,12],[25,12],[25,17],[5,17]])
            ground = dict(id="ground", decision="accepted",
                          source=[[28,12],[30,12],[30,17],[28,17]])
            for case, candidates in enumerate(([outside,cross], [outside], [outside,sliver], [outside,dark],
                                                [outside,ground])):
                model["candidates"] = candidates
                exclusions = []
                with patch("meteor_align.stitch_meteor_layer.geometry",return_value=(chart,pto,[stamp])):
                    preview = preview_composite(project, lambda:False, outside=exclusions)
                self.assertEqual(exclusions, ["meteor · outside"])
                self.assertTrue(all(c["decision"] == "accepted" for c in candidates))
                stage = out/f"formal-{case}"
                stage.mkdir()
                plan = formal.PairPlan(composition, (64,64), chart, [], [],
                                       [(source, model, [c["source"] for c in candidates])], sky)
                formal.write_pair(target,plan,{"percent":100},out,stage,lambda _:None,lambda:False)
                layer = tifffile.imread(stage/"流星透明层.tif")
                composite = tifffile.imread(stage/"流星合成图.tif")
                np.testing.assert_array_equal(preview, display_pixels(composite, False, profile))
                # Supply the known panorama tile; exercise the actual HD meteor compositor on a viewport ROI.
                seams = Mock()
                seams.renderer.return_value = SimpleNamespace()
                with patch.object(formal, "geometry", return_value=(chart,pto,[stamp,signature(target)])):
                    for layer_only in (False, True):
                        viewport = MeteorViewportSource(project, preview_seams=seams, layer_only=layer_only)
                        renderer = viewport.renderer(composition, (64,64), [target])
                        bounds = (0, 27, 22, 37)
                        actual = renderer.composite_window(base[27:37,:22], bounds, profile, lambda: False)
                        expected = layer if layer_only else composite
                        np.testing.assert_array_equal(actual, display_pixels(expected[27:37,:22], False, profile))
                if cross in candidates:
                    self.assertGreater(layer[31,0,3], 0)
                    self.assertGreater(layer[31,16,3], 0)
                    self.assertFalse(layer[:,7:12,3].any())
                    self.assertFalse(layer[:,3:5,3].any())
                    np.testing.assert_array_equal(composite[:,3:5], base[:,3:5])
                else:
                    self.assertFalse(layer.any())
                    np.testing.assert_array_equal(composite, base)
