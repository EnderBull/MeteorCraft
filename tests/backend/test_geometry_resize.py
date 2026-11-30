"""Portable tests for pure output-resolution changes, without Hugin or photo data."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from meteor_align.geometry_migration import equivalent, migrate
from meteor_align import stitch_meteor
from meteor_align.project import binding, load_project, save_project, signature


class TestPureResize(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        env = patch.dict(os.environ,{"METEOR_CACHE_ROOT":str(self.folder/"cache")})
        env.start()
        self.addCleanup(env.stop)
        self.raw = [self.folder/p for p in ("one.tif","two.tif","meteor.tif")]
        for path in self.raw:
            tifffile.imwrite(path,np.zeros((30,40,3),np.uint16),photometric="rgb")
        self.old = self.record("old",(357,263),(31,302,22,239))
        self.new = self.record("new",(536,395),(47,454,33,359),exposure=2)

    def record(self, tag, shape, crop, *, fov=180, lens_fov=60, yaw=0, exposure=0):
        pto = self.folder/(tag+".pto")
        image = self.folder/(tag+".tif")
        w,h = shape
        x,r,y,b = crop
        size = [r-x,b-y]
        content = [f'p f4 w{w} h{h} v{fov} S{x},{r},{y},{b} E1 n"TIFF_m"']
        for index,path in enumerate(self.raw[:2]):
            content.append(f'i w40 h30 f0 v{lens_fov} r0 p0 y{index+yaw} Eev{exposure} n"{path}"')
        content.append('c n0 N1 x20 y15 X21 Y15 t0')
        meta = dict(bounds=[[x+1,y+1],[r-2,b-2]],layers=[[50,50],[51,53]],wrap=False)
        content.append("# meteorcraft-render "+json.dumps(meta))
        pto.write_text("\n".join(content)+"\n",encoding="utf8")
        tifffile.imwrite(image,np.zeros((size[1],size[0],3),np.uint16),photometric="rgb")
        return dict(flavor="desktop_stitch",image=str(image),image_signature=signature(image),size=size,
                    stitch_geometry=dict(pto=signature(pto),sources=[signature(p) for p in self.raw[:2]]))

    def _project(self):
        chart,_,deps = stitch_meteor.geometry(self.old)
        pair = binding(self.raw[-1],self.old["image"])
        camera = dict(size=[40,30],kind="rectilinear",focal=70.0,
                      params=np.zeros(8).tolist(),orientation=np.eye(3).tolist())
        correction = [[.5,.3],[.7,-.4],[-.8,.1],[1.3,.4],[.2,.9],[.3,-1.2]]
        model = dict(chart=chart,camera=camera,correction=correction,
                     base_identity=stitch_meteor.base_identity(self.old,chart,deps),geometry_signature=deps[0])
        targets = stitch_meteor.forward([[7.,8.],[25.,18.]],model).tolist()
        measurements = (np.asarray(targets) + [2,1]).tolist()
        model["holdout"] = [
            dict(hip=i,source=source,target=target,predicted=predicted)
            for i,(source,target,predicted) in enumerate(zip([[7.,8.],[25.,18.]],measurements,targets))
        ]
        model["original_pairs"] = [dict(hip=1,source=[7.,8.],original=[8.,8.],canvas=measurements[0],
                                        frame=self.raw[0].name)]
        bbox = [[17.,12.],[21.,12.],[21.,15.],[17.,15.]]
        model["candidates"] = [
            dict(id="candidate-1",source=bbox,outline=(np.asarray(bbox)+1).tolist(),decision="accepted",
                 target=stitch_meteor.forward(bbox,model).tolist()),
            dict(id="candidate-2",source=bbox,decision="rejected",target=[]),
        ]
        row = dict(id="meteor",path=str(self.raw[-1]),binding=pair,stitch_alignment=model,
                   calibration=dict(mode="stitch_manual"),metrics=dict(holdout_stars=2,point_count=8,
                       holdout_p95_px=2.2,holdout_median_px=2.1,residuals_px=[1.,2.], migration_original_stars=1,
                       migration_original_p95_px=1.3),
                   manual_points=dict(binding=pair,pairs=[[[7.,8.],[25.,18.]],measurements]))
        return dict(reference=self.old["image"],meteorcraft_ui=dict(selected_reference=self.old),sources=[row])

    def test_missing_previous_preview_retains_source_review_on_reopen_and_relocation(self):
        project = self._project()
        project["schema_version"] = 1
        path = self.folder/"project.json"
        save_project(path,project)
        Path(self.old["image"]).unlink()
        reopened = load_project(path)
        source = project["sources"][0]
        row, = reopened["sources"]
        self.assertEqual(row["stitch_alignment"]["candidates"],source["stitch_alignment"]["candidates"])
        self.assertIn("stitch_migration_error",row)
        chart,_,deps = stitch_meteor.geometry(self.new)
        model = dict(chart=chart,camera=deepcopy(source["stitch_alignment"]["camera"]))
        with patch.object(stitch_meteor,"prepare",return_value={}), patch.object(stitch_meteor,"solve",return_value=(model,{})) as solve:
            updated, = migrate(reopened,self.new,lambda:False)
        solve.assert_called_once()
        self.assertNotIn("stitch_migration_error",updated)
        self.assertTrue(stitch_meteor.current_alignment(updated,binding(row["path"],self.new["image"]),
                                                        stitch_meteor.base_identity(self.new,chart,deps)))
        for old,new in zip(source["stitch_alignment"]["candidates"],updated["stitch_alignment"]["candidates"]):
            for field in ("id","source","decision","outline"):
                self.assertEqual(old.get(field),new.get(field))

    def test_pure_resize_with_asymmetric_crop_and_offcenter_rounding(self):
        self.assertTrue(equivalent(self.old,self.new))
        project = self._project()
        old = deepcopy(project["sources"][0])
        with patch.object(stitch_meteor,"peaks",side_effect=AssertionError("read stars")), \
                patch.object(stitch_meteor,"prepare",side_effect=AssertionError("prepared stars")), \
                patch.object(stitch_meteor,"solve",side_effect=AssertionError("solved")):
            [current] = migrate(project,self.new,lambda:False)
        self.assertEqual(project["sources"][0],old)
        self.assertNotIn("stitch_migration_error",current)
        chart,_,deps = stitch_meteor.geometry(self.new)
        pair = binding(self.raw[-1],self.new["image"])
        self.assertTrue(stitch_meteor.current_alignment(current,pair,stitch_meteor.base_identity(self.new,chart,deps)))
        self.assertEqual(current["manual_points"]["binding"],pair)
        factor = 536/357
        def expected(points):
            return (np.asarray(points)-[147,109])*factor + [220.5,164]
        original, moved = old["stitch_alignment"], current["stitch_alignment"]
        self.assertEqual(moved["chart"]["center"],[220.5,164])
        self.assertAlmostEqual(moved["chart"]["scale"],original["chart"]["scale"]*factor)
        self.assertEqual(moved["camera"],original["camera"])
        for before,after in zip(original["candidates"],moved["candidates"]):
            for field in ("source","outline","decision"):
                self.assertEqual(before.get(field),after.get(field))
            raw = before.get("outline",before["source"])
            np.testing.assert_allclose(after["target"],expected(stitch_meteor.forward(raw,original)),rtol=0,atol=1e-10)
        for first,last in zip(original["holdout"],moved["holdout"]):
            self.assertEqual(last["source"],first["source"])
            for key in ("target","predicted"):
                np.testing.assert_allclose(last[key],expected(first[key]),rtol=0,atol=1e-10)
        first,last = original["original_pairs"][0],moved["original_pairs"][0]
        self.assertEqual(last["original"],first["original"])
        self.assertEqual(last["source"],first["source"])
        np.testing.assert_allclose(last["canvas"],expected(first["canvas"]),rtol=0,atol=1e-10)
        self.assertEqual(current["manual_points"]["pairs"][0],old["manual_points"]["pairs"][0])
        np.testing.assert_allclose(current["manual_points"]["pairs"][1],expected(old["manual_points"]["pairs"][1]))
        for key,value in old["metrics"].items():
            if key.endswith("_px"):
                np.testing.assert_allclose(current["metrics"][key],np.asarray(value)*factor)
            else:
                self.assertEqual(current["metrics"][key],value)

    def test_cropping_lens_and_view_changes_do_not_take_the_fast_path(self):
        self.assertFalse(equivalent(self.old,self.record("different-yaw",(536,395),(47,454,33,359),yaw=1)))
        self.assertFalse(equivalent(self.old,self.record("different-lens",(536,395),(47,454,33,359),lens_fov=61)))
        self.assertFalse(equivalent(self.old,self.record("different-fov",(536,395),(47,454,33,359),fov=179)))
        self.assertFalse(equivalent(self.old,self.record("shifted-crop",(536,395),(48,455,33,359))))
        self.assertFalse(equivalent(self.old,self.record("changed-aspect",(536,395),(47,454,33,360))))

    def test_exact_integer_downscale_preserves_the_same_geometry(self):
        full = self.record("doubled",(714,526),(62,604,44,478))
        self.assertTrue(equivalent(full,self.old))


if __name__ == "__main__":
    unittest.main(verbosity=2)
