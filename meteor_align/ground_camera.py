"""地景像素与相机射线：兼容旧统一内参与逐帧镜头模型。"""
import numpy as np
from .scene_graph import camera_rays


def profile(ground,source_id):
    payload=ground.get('camera_profiles',{}).get(source_id)
    if payload is None:return None
    from .astrometry import model_class
    model_class()
    from meteoralign.camera_calibration import CameraCalibrationProfile
    return CameraCalibrationProfile.from_json_payload(payload)


def rays(points,ground,source_id):
    p=profile(ground,source_id)
    if p:
        return p.pixel_to_camera_ray_points(points)
    if lens := ground.get('relative_lens'):
        from .relative_lens import unwarp
        points = unwarp(points, lens)
    return camera_rays(points,ground['intrinsics'])


def pixels(vectors,ground,source_id):
    p=profile(ground,source_id)
    if p:return np.concatenate([p.camera_ray_to_pixel_points(vectors[k:k+65536]) for k in range(0,len(vectors),65536)])
    f,cx,cy=ground['intrinsics'];v=np.asarray(vectors)
    result=np.c_[f*v[:,0]/np.maximum(v[:,2],1e-8)+cx,-f*v[:,1]/np.maximum(v[:,2],1e-8)+cy];result[v[:,2]<=0]=np.nan
    if lens := ground.get('relative_lens'):
        from .relative_lens import warp
        width, height = ground['source_size']
        if lens.get('kind') == 'radial_inverse_v1':
            center = np.asarray(lens['center'])
            corner = np.maximum(np.abs(center), np.abs([width-1, height-1] - center))
            radius = np.linalg.norm(corner) / lens['span']
            ideal_limit = lens['span'] * radius * (1 + lens['k'] * radius**2)
            valid = np.linalg.norm(result-center, axis=1) <= ideal_limit + 1e-7
            result[valid] = warp(result[valid], lens)
            valid &= ((result >= -1e-7) & (result <= np.array([width-1, height-1])+1e-7)).all(axis=1)
            result[~valid] = np.nan
            return result
        pad = lens['span'] * .04
        valid = (np.isfinite(result).all(1) & (result >= -pad).all(1)
                 & (result <= [width - 1 + pad, height - 1 + pad]).all(1))
        result[valid] = warp(result[valid], lens)
        result[~valid] = np.nan
    return result


def normalized_points(points,ground,source_id):
    v=rays(points,ground,source_id);f,cx,cy=ground['intrinsics']
    return np.c_[f*v[:,0]/v[:,2]+cx,-f*v[:,1]/v[:,2]+cy]
