"""Adjacent real sky must receive colour correction inside a protected envelope."""
import numpy as np
from meteor_align.local_matte import terrain_envelope
from meteor_align.render_sampling import sample_region
p=np.ones((64,64),np.float32);p[40:]=0
wide=terrain_envelope(p,'sky_bearing',wide=True)
narrow=terrain_envelope(p,'sky_bearing',wide=False)
assert wide[36,30]>.9 and narrow[36,30]==0
q=np.array([[[30,36],[30,48]]],np.float32)
data=np.full((64,64,3),10000,np.float32)
model=dict(exposure_log=[0,0,0],radial_log=0,encoding='linear',residual_to_offsets=True,field=np.full((9,9,3),.1).tolist())
rgb,edge,alpha=sample_region(data,wide,q,[0,0,0],model,1.,narrow,[0,0,0])
assert np.max(abs(rgb[0,0]-10000*np.exp(.1)))<.01
assert np.max(abs(rgb[0,1]-10000))<.01
assert alpha[0,0]>.9  # Ownership still protects sky next to the mountain.
rgb,_,_=sample_region(data,wide,q,[1500,1500,1500],model,1.,narrow,[0,0,0])
assert np.max(abs(rgb[0,0]-10000*np.exp(.1)))<.01
assert np.max(abs(rgb[0,1]-11500))<.01
print('Protected adjacent sky corrected; actual terrain and geometry retained')
