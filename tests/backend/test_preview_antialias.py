import numpy as np
from meteor_align.render_sampling import sample_region
y,x=np.mgrid[:512,:512];checker=((x+y)%2*50000+5000).astype(np.uint16)
image=np.repeat(checker[:,:,None],3,2);y,x=np.mgrid[:64,:64];q=np.stack([x*8.01+4,y*8.01+4],-1).astype(np.float32)
matte=np.zeros((32,32),np.float32)
plain,weight,alpha=sample_region(image,matte,q,[0,0,0])
filtered,w,a=sample_region(image,matte,q,[0,0,0],antialias=True)
assert np.array_equal(weight,w) and np.array_equal(alpha,a)
assert np.mean(abs(filtered-30000))<np.mean(abs(plain-30000))*.05
assert np.max(abs(filtered-30000))<2
print('Minified checkerboard aliases removed; geometric weights and alpha unchanged')
