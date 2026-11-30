"""Bounded scheduling, exact supported sampling, reusable caches and checkpoints."""
from pathlib import Path
import tempfile
import os,json,time,threading
from unittest.mock import patch
import numpy as np,cv2
temp=tempfile.TemporaryDirectory(prefix='performance-');OUT=Path(temp.name)
from meteor_align import storage
storage.bind_project(OUT/'test.json')
from meteor_align import performance as p
with patch.object(p,'available_memory',return_value=32*1024**3),patch.object(p.os,'cpu_count',return_value=8):
    assert p.workers()==4
    with patch('meteor_align.storage.config',return_value=dict(performance_mode='eco')):assert p.workers()==1
with patch.object(p,'available_memory',return_value=1024**3):assert p.workers()==1
running=peak=0;lock=threading.Lock()
def job(i):
    global running,peak
    with lock:running+=1;peak=max(peak,running)
    time.sleep(.003*(5-i%5))
    with lock:running-=1
    return i
with patch.object(p,'workers',return_value=3):assert list(p.ordered_map(job,range(12)))==list(range(12))
assert peak==3
from meteor_align.reuse_cache import ReuseCache
cache=ReuseCache('unit',time.time_ns());calls=[]
def compute():calls.append(1);return dict(value=np.arange(8))
assert np.array_equal(cache.fetch(['a'],compute,True)['value'],cache.fetch(['a'],compute,True)['value'])
assert len(calls)==1 and cache.hits==1
cache.fetch(['b'],compute,True);assert len(calls)==2
from meteor_align.render_sampling import sample_region,ground_coordinates
from meteor_align.blend_weights import feather_weights
rng=np.random.default_rng(8);data=rng.integers(0,65536,(60,90,3),dtype=np.uint16);matte=rng.random((32,32),dtype=np.float32)
y,x=np.mgrid[:100,:140];q=np.stack((x-25,y-15),axis=2).astype(np.float32);q[0,0]=np.nan
rgb,edge,alpha=sample_region(data,matte,q,[10,-20,3]);safe=np.nan_to_num(q,nan=-10000)
expected_edge=feather_weights(safe.reshape(-1,2),(90,60),True).reshape(100,140)
expected_rgb=cv2.remap(data,safe[:,:,0],safe[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).astype(np.float32)+[10,-20,3]
expected_alpha=cv2.remap(matte,((safe[:,:,0]+.5)*32/90-.5).astype(np.float32),((safe[:,:,1]+.5)*32/60-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
assert np.array_equal(edge,expected_edge)
assert np.array_equal(rgb[edge>0],expected_rgb[edge>0]) and np.allclose(alpha[edge>0],expected_alpha[edge>0],atol=1e-7,rtol=0)
from meteor_align.panorama import StereoCanvas
from meteor_align.catalog_solver import vectors
from meteor_align.ground_camera import pixels
canvas=StereoCanvas([0,0],[-.2,-.2],.004,[100,80]);ground=dict(poses={'a':np.eye(3).tolist()},intrinsics=[100,45,30])
y,x=np.mgrid[:80,:100];expected=pixels(vectors(canvas.pixel_to_sky_points(np.c_[x.ravel(),y.ravel()])),ground,'a').reshape(80,100,2).astype(np.float32)
actual=ground_coordinates(canvas,ground,'a',rows=7)
assert np.allclose(actual,expected,equal_nan=True,atol=1e-5)
from meteor_align.local_checkpoint import LocalCheckpoint
folder=OUT/('checkpoint-'+str(time.time_ns()));recipe=OUT/'recipe.json';recipe.write_text('{}')
cp=LocalCheckpoint(folder,recipe,{},[recipe]);assert not cp.due(5,20);cp.last_write-=121;assert cp.due(5,20)
for n in range(5):cp.write(n+1,[],None,dict(v=np.arange(10)+n))
meta,arrays=cp.read();assert meta['index']==5 and arrays['v'][0]==4
assert len(list(cp.array_folder.glob('frame-slot-*.npz')))==3 and not list(folder.glob('*.npz'))
cp.close()
result=dict(status='passed',ordered_bounded_workers=peak,cache_hits=cache.hits,sampling_rgb_exact_alpha_error_below_1e_7=True,ground_block_equivalent=True,checkpoint_slots=3)
(OUT/'unit-results.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
