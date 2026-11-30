"""Dense background sampling must match scalar coordinates across remap blocks."""
import numpy as np
from meteor_align.photometric_pipeline import sample_points
y,x=np.mgrid[:64,:96]
image=np.stack([x,y,x+y],axis=2).astype(np.float32)
points=np.tile(np.array([[12.,30.],[70.,50.],[-5.,20.]],np.float32),(24000,1))
got=sample_points(image,points)
want=np.tile(np.array([[12,30,42],[70,50,120],[0,0,0]],np.float32),(24000,1))
assert np.array_equal(got,want)
assert np.array_equal(sample_points(image[:,:,0],points)[:,0],want[:,0])
print('Dense sampling across OpenCV remap blocks passed')
