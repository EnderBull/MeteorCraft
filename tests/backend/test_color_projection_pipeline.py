"""Independent numerical acceptance for source fields and projection boundaries."""
import numpy as np
from meteor_align.photometric_field import fit,evaluate
from meteor_align.photometric_pipeline import correct_samples
from meteor_align.multiband import MultiBand
from meteor_align.projection_family import CLASSES
from meteor_align.local_framing import FramedCanvas
from meteor_align.render_sampling import sample_region

rng=np.random.default_rng(31);n=3;m=1200
xy=rng.uniform(-.7,.7,(n,m,2));truth=rng.uniform(.03,.17,(m,3))
drift=np.stack([.04*xy[i,:,0]-.025*xy[i,:,1]+i*.015 for i in range(n)])
samples=np.array([truth*np.exp(-drift[i,:,None]) for i in range(n)])
result=fit(samples,np.ones((n,m),bool),xy)
assert result['status']=='accepted',result
before=np.median(abs(np.log(samples[0]/samples[1])))
corrected=[samples[i]*np.exp(evaluate(result['fields'][i],xy[i])) for i in range(n)]
assert np.median(abs(np.log(corrected[0]/corrected[1])))<before*.35
assert fit(samples,np.zeros((n,m),bool),xy)['status']=='skipped'
# Source-space evaluation is independent of output canvas, row chunking and mask.
rgb=np.full((32,40,3),12000,np.float32);yy,xx=np.mgrid[:32,:40];coords=np.stack([xx,yy],-1)
parameters=dict(encoding='linear',exposure_log=[.1,.1,.1],radial_log=.2,field=result['fields'][0])
a=correct_samples(rgb,coords,(40,32),parameters,.8,np.ones((32,40)))
b=np.concatenate([correct_samples(rgb[:17],coords[:17],(40,32),parameters,.8,np.ones((17,40))),correct_samples(rgb[17:],coords[17:],(40,32),parameters,.8,np.ones((15,40)))])
assert np.array_equal(a,b)
assert np.array_equal(correct_samples(rgb,coords,(40,32),parameters,0),rgb)
assert np.isfinite(a).all() and a.min()>0
# Cube face filtering must not bleed into an unrelated neighboring face.
image=np.zeros((80,120,3),np.float32)
for face in range(6):image[(face//3)*40:(face//3+1)*40,(face%3)*40:(face%3+1)*40]=1000*(face+1)
blend=MultiBand(7,tiles=(3,2));blend.add(image,np.ones((80,120),np.float32))
assert np.max(abs(blend.finish()-image))<.01
cube=CLASSES['cubemap']([110,25],[.005,.005],.01,[600,400],17,True)
try:FramedCanvas(cube,{'zoom':1.5})
except ValueError:pass
else:raise AssertionError('cube layout must stay fixed')
fish=CLASSES['fisheye']([0,0],[-np.pi,-np.pi],.01,[628,628])
assert np.isnan(fish.pixel_to_sky_points([[0,0]])).all()
# Holes remain transparent/unsupported after color changes.
q=coords.astype(float);q[:8]=np.nan
_,weights,_=sample_region(rgb,np.zeros((8,8),np.float32),q,[0,0,0],parameters,1.,np.zeros((8,8),np.float32))
assert np.all(weights[:8]==0)
print('Background fusion, source invariance, no cross-face bleed, finite domain and transparency passed')
