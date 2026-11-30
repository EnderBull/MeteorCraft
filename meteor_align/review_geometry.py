"""Suggested overlap positions, explicitly not automatic defect coordinates."""
import numpy as np,tifffile
from .local_projection import make_local_canvas
from .local_framing import FramedCanvas
from .catalog_solver import vectors
from .ground_camera import pixels
from .astrometry import bound_model

def canvas_for(scene,state):
    r,p,s=scene
    c,_=make_local_canvas(r,p,s,state.get('projection','auto'),state.get('roll',0),state.get('pitch',0),1000,yaw_deg=state.get('yaw',0))
    return FramedCanvas(c,state.get('framing',{}))

def suggested_point(scene,state,ids):
    c=canvas_for(scene,state);xx,yy=np.meshgrid(np.linspace(.03,.97,70),np.linspace(.05,.95,45));uv=np.c_[xx.ravel(),yy.ravel()];sky=c.pixel_to_sky_points(uv*(np.asarray(c.size)-1));valid=[]
    for item in scene[1]['sources']:
        if item['id'] not in ids:continue
        g=scene[2]['ground'];sid=item['id']
        if sid in g['poses']:q=pixels(vectors(sky)@np.asarray(g['poses'][sid]).T,g,sid)
        elif item.get('astrometry'):q=bound_model(item['astrometry'],item['path']).sky_to_pixel_points(sky)
        else:continue
        with tifffile.TiffFile(item['path']) as t:h,w=t.pages[0].shape[:2]
        valid.append(np.isfinite(q).all(1)&(q[:,0]>0)&(q[:,0]<w)&(q[:,1]>0)&(q[:,1]<h))
    if not valid:return None
    mask=np.logical_and.reduce(valid)
    if not mask.any():mask=np.logical_or.reduce(valid)
    if not mask.any():return None
    points=uv[mask];return points[np.argmin(np.linalg.norm(points-np.median(points,axis=0),axis=1))].tolist()
