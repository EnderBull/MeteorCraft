"""Known-coordinate export numerics and bounded failure-journal retry."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import sys,json,copy,uuid
import numpy as np,tifffile
from PIL import ImageCms
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
temp=tempfile.TemporaryDirectory(prefix='input8-export-');OUT=Path(temp.name)
import meteor_align.final_export as export
import meteor_align.batch_solver as batch
size=320
icc=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
tags=[(34675,'B',len(icc),icc,False)]
def write(name,value):
    p=OUT/(name+'.tif');tifffile.imwrite(p,value,photometric='rgb',metadata=None,extratags=tags);return str(p)
base=np.full((size,size,3),60,np.uint8);source=np.full_like(base,[120,90,70])
b8=write('base8',base);s8=write('source8',source);s16=write('source16',source.astype('uint16')*257)
class Mapping:
    def __init__(self):
        self.source=SimpleNamespace(camera_calibration_profile=SimpleNamespace(base_projection_type='rectilinear'),image_width_px=size,image_height_px=size)
        self.target=SimpleNamespace(image_width_px=size,image_height_px=size)
    def forward(self,x):return np.asarray(x,float)
    def inverse(self,x):return np.asarray(x,float)
project=dict(reference=b8,reference_astrometry={},sources=[dict(id='meteor',path=s8,enabled=True,polygons=[[[100,100],[200,100],[200,200],[100,200]]],feather_px=10,expansion_px=0)])
run=OUT/uuid.uuid4().hex
# Numeric fixture only: astrometric coverage is verified separately on real photographs.
with patch.object(export,'mapping_factory',lambda p:lambda i:Mapping()), patch('meteor_align.astrometry.bound_model',lambda *a:Mapping().target), patch('meteor_align.meteor_coverage.inspect_canvas',lambda *a:dict(blocked=False)), patch('meteor_align.meteor_coverage.summary',lambda *a:'known identity coverage'):
    first=export.export_final(project,run/'8',False)
    project['sources'][0]['path']=s16
    second=export.export_final(project,run/'mixed',False)
    for a,b in zip(first['files'],second['files']):
        assert np.array_equal(tifffile.imread(a),tifffile.imread(b))
        with tifffile.TiffFile(a) as image:
            assert image.pages[0].dtype==np.uint16
            assert image.pages[0].tags['XResolution'].value==(300,1)
    assert np.all(tifffile.imread(first['files'][0])==60*257)
    assert np.max(np.abs(tifffile.imread(first['files'][1])[150,150,:3].astype(int)-np.array([120,90,70])*257))<=1
calls=[]
class Solver:
    def __init__(self,settings,*args):self.settings=settings
    def solve(self,path,*args,**kwargs):calls.append(path);raise ValueError('test: no reliable star match')
p=dict(sources=[dict(id=str(i),path=write('retry'+str(i),source),enabled=True,content_role='sky') for i in range(4)])
def run_batch(folder):return batch.run_batch_job(p,dict(reuse_existing=True),run/folder,lambda *a:None,lambda *a:None,lambda:False,Solver)
r=run_batch('first');assert len(calls)==4
calls.clear();r=run_batch('same');assert not calls and r['cached_attempts']==4
with patch.object(batch,'INPUT_VERSION','new-input-reader'):
    r=run_batch('updated');assert len(calls)==4
(OUT/'checks.json').write_text(json.dumps(dict(status='passed',analytic_mapping_fixture=True,export8_equals_mixed=True,dpi300=True,old_failure_retried_on_input_version_change=True,unchanged_failure_not_repeated=True)),encoding='utf-8')
print('Export and retry checks passed')
