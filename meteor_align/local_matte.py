"""保留细树枝的摄影地景遮罩，不作为天文校准蒙版。"""
import cv2,numpy as np
from .sky_region import recovered_sky_region, strict_sky_mask


def terrain_envelope(probability, role, wide=False):
    """保留完整地物及邻近天空；避开细枝抠图造成的晕边。"""
    if role=='sky':return np.zeros_like(probability,dtype=np.float32)
    if role=='ground':return np.ones_like(probability,dtype=np.float32)
    # 灰色低置信度天空不能直接当作地景，否则会把整块天空贴错位置。
    _,labels,stats,_=cv2.connectedComponentsWithStats((probability<.5).astype('uint8'),8)
    keep=np.zeros(len(stats),bool)
    for label in range(1,len(stats)):
        region=labels==label
        keep[label]=stats[label,cv2.CC_STAT_AREA]>=16 and np.count_nonzero(probability[region]<.05)>=8
    mask=keep[labels].astype('float32')
    radius=15 if wide else 3
    mask=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(radius,radius)))
    if wide:mask=cv2.GaussianBlur(mask,(0,0),2)
    return mask


def restricted_sky(item):
    return item.get('content_role') == 'sky' and bool(item.get('sky_edge_exclusion_required'))


def strict_sky_sampling(item):
    return restricted_sky(item) or recovered_sky_region(item)


def sky_matte(probability, item, wide=False):
    """Keep the independent terrain envelope and add strict sky exclusions where needed."""
    if restricted_sky(item):
        return 1. - probability
    matte=terrain_envelope(probability, item['content_role'], wide=wide)
    if recovered_sky_region(item):
        matte=np.maximum(matte,1.-strict_sky_mask(probability))
    return matte


def terrain_matte(image, probability, role):
    if role=='sky':return np.zeros((320,320),np.float32),dict(method='reviewed_sky')
    h,w=image.shape[:2];mw=min(w,2000);mh=round(h*mw/w)
    gray=cv2.resize(image[:,:,1],(mw,mh),interpolation=cv2.INTER_AREA).astype('float32')
    prob=cv2.resize(probability,(mw,mh),interpolation=cv2.INTER_LINEAR)
    # 闭运算估计细枝周围的亮天空；不将整个树冠包围盒当作不透明地景。
    background=cv2.morphologyEx(gray,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(41,41)))
    detail=np.clip((background-gray-.08*background)/(background*.25+128),0,1)
    matte=detail*np.clip((.85-prob)/.25,0,1)
    cols=[];rows=[]
    for x in range(320):
        sky=np.flatnonzero(probability[:,x]>.8)
        if len(sky) and 5<sky[-1]<310:cols.append(x);rows.append(sky[-1])
    line=None
    if len(cols)>100:
        x=np.asarray(cols,float);y=np.asarray(rows,float);best=None;rng=np.random.default_rng(33)
        for _ in range(300):
            a,b=rng.choice(len(x),2,replace=False)
            if abs(x[a]-x[b])<30:continue
            slope=(y[a]-y[b])/(x[a]-x[b]);intercept=y[a]-slope*x[a]
            if abs(slope)>1.2:continue
            inside=np.abs(slope*x+intercept-y)<4
            score=int(inside.sum())
            if best is None or score>best[0]:best=(score,inside)
        if best is not None and best[0]>=45:
            slope,intercept=np.polyfit(x[best[1]],y[best[1]],1);line=[float(slope),float(intercept)]
            yy,xx=np.mgrid[:mh,:mw];distance=(yy+.5)*320/mh-.5-(slope*((xx+.5)*320/mw-.5)+intercept)
            land=np.clip((distance-1)/3,0,1)*np.clip((.8-prob)/.3,0,1)
            matte=np.maximum(matte,land)
    return matte.astype('float32'),dict(method='coarse_sky_envelope_dark_branch_detail_and_robust_horizon',horizon_line=line,grid_size=[mw,mh],scope='photographic alpha only; not learned confidence or astrometric calibration')
