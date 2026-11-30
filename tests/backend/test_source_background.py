"""Recover source differences without flattening a common real sky gradient."""
import numpy as np
from meteor_align.photometric_field import fit,evaluate
y,x=np.mgrid[-.6:.6:40j,-.8:.8:60j]
xy=np.c_[x.ravel(),y.ravel()]
truth=np.repeat((.1+.03*np.sin(x*2)+.04*y)[...,None],3,2).reshape(-1,3)
v=np.ones(len(xy),bool)
field=fit([truth,truth*np.exp(.18*x.ravel()[:,None])],[v,v],[xy,xy])
assert field['status']=='accepted'
a=truth*np.exp(evaluate(field['fields'][0],xy))
b=truth*np.exp(.18*x.ravel()[:,None]+evaluate(field['fields'][1],xy))
assert np.median(abs(np.log(a/b)))<.02
# The fitted corrections have no arbitrary global darkening degree of freedom.
assert np.max(abs(evaluate(field['fields'][0],xy)+evaluate(field['fields'][1],xy)))<1e-5
for grid in (5,9):
 assert np.max(abs(evaluate(np.full((grid,grid,3),.02),xy)-.02))<1e-8
flat=fit([truth,truth],[v,v],[xy,xy])
assert flat['status']!='accepted'
print('Source gradients, zero common shift and legacy field compatibility passed')
