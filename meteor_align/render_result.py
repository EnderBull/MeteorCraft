"""Alpha-aware sampling of an existing RGBA image."""
import numpy as np
import cv2


def sample_rgba(image,coords,antialias=False):
    """Premultiplied-alpha sampling; source-density inspection remains separate."""
    q=np.asarray(coords,np.float32);a=image[:,:,3].astype(np.float32)/65535
    rgb=image[:,:,:3].astype(np.float32)*a[:,:,None]
    if antialias and min(q.shape[:2])>2:
        dx=q[1:-1,2:]-q[1:-1,1:-1];dy=q[2:,1:-1]-q[1:-1,1:-1]
        step=np.sqrt(np.abs(dx[:,:,0]*dy[:,:,1]-dx[:,:,1]*dy[:,:,0]))
        sigma=max(0.,float(np.nanmedian(step))*.5-.5)
        if sigma>.2:
            rgb=cv2.GaussianBlur(rgb,(0,0),sigma);a=cv2.GaussianBlur(a,(0,0),sigma)
    alpha=cv2.remap(a,q[:,:,0],q[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    color=cv2.remap(rgb,q[:,:,0],q[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    result=np.empty((*q.shape[:2],4),np.uint16)
    result[:,:,:3]=np.rint(color/np.maximum(alpha[:,:,None],1e-9)).clip(0,65535).astype(np.uint16)
    result[:,:,3]=np.rint(alpha*65535).clip(0,65535).astype(np.uint16);result[:,:,:3][result[:,:,3]==0]=0
    return result
