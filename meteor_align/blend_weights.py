"""在原图坐标中定义平滑羽化，输出分辨率不参与参数选择。"""
import numpy as np


def feather_weights(coords,size,balanced=False):
    width,height=size
    xy=np.asarray(coords)
    valid=np.isfinite(xy).all(axis=1)&(xy[:,0]>=0)&(xy[:,0]<=width-1)&(xy[:,1]>=0)&(xy[:,1]<=height-1)
    edge=np.minimum.reduce((xy[:,0],width-1-xy[:,0],xy[:,1],height-1-xy[:,1]))
    distance=max(1.,min(width,height)*.25) if balanced else 160.
    t=np.where(valid,np.clip((edge+1)/distance,0,1),0)
    # smoothstep 两端斜率为零；仅改变混合权重，不卷积图像细节。
    return (t*t*(3-2*t) if balanced else t).astype(np.float32)
