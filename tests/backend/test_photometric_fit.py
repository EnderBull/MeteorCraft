import numpy as np
from meteor_align.photometric_fit import fit
rng=np.random.default_rng(21);n=5;m=2000
xy=rng.uniform(-.75,.75,(n,m,2));truth=rng.uniform(.04,.16,(m,3));exposure=np.array([[0,0,0],[.12,.1,.08],[-.08,-.07,-.09],[.05,.03,.04],[.01,.02,.01]])
radial=.22
samples=np.array([truth*np.exp(-exposure[i]-radial*(xy[i]**2).sum(1)[:,None]) for i in range(n)])
valid=np.ones((n,m),bool);r=fit(samples,valid,xy)
assert r['status']=='accepted',r
assert abs(r['radial_log']-radial)<1e-4
assert np.max(abs(np.asarray(r['exposure_log'])-exposure))<1e-4
bad=valid.copy();bad[-1]=False
assert fit(samples,bad,xy)['status']=='skipped'
print('Known exposure/vignette recovery and disconnected refusal passed')
