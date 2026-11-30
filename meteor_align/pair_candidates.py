"""Conservative geometry-first candidate pairs; uncertain pairs remain eligible."""
import itertools
import numpy as np

def candidates(items,feature_indices):
    from .astrometry import bound_model
    from .catalog_solver import vectors
    cones={}
    for i in feature_indices:
        item=items[i]
        if not item.get('astrometry'):continue
        try:
            model=bound_model(item['astrometry'],item['path']);w,h=model.image_width_px,model.image_height_px
            points=np.array([[(w-1)/2,(h-1)/2],[0,0],[w-1,0],[0,h-1],[w-1,h-1]])
            v=vectors(model.pixel_to_sky_points(points))
            radius=float(np.arccos(np.clip(v[1:]@v[0],-1,1)).max())
            if np.isfinite(v).all() and np.isfinite(radius):cones[i]=(v[0],radius)
        except (ValueError,KeyError,OSError):pass
    primary=[];reserve=[]
    for i,j in sorted(itertools.combinations(feature_indices,2),key=lambda ij:abs(ij[0]-ij[1])):
        plausible=True
        if i in cones and j in cones and abs(i-j)>2:
            a,ra=cones[i];b,rb=cones[j]
            # Very generous margin for time-separated sky/ground orientation.
            plausible=np.arccos(np.clip(a@b,-1,1))<=ra+rb+np.deg2rad(20)
        (primary if plausible else reserve).append((i,j))
    return primary,reserve

def rescue_pairs(reserve,edges):
    degree={};component={i:{i} for pair in reserve for i in pair}
    for edge in edges:
        a,b=edge['source'],edge['target'];degree[a]=degree.get(a,0)+1;degree[b]=degree.get(b,0)+1
        component.setdefault(a,{a});component.setdefault(b,{b})
        joined=component[a]|component[b]
        for i in joined:component[i]=joined
    return [(a,b) for a,b in reserve if degree.get(a,0)<2 or degree.get(b,0)<2 or b not in component.get(a,{a})]


def relative_candidates(source_ids, matched, other_edges):
    """Seed neighbours, wraparound and cross-row candidates; keep a full reserve."""
    ids = list(matched)
    pairs = list(itertools.combinations(ids, 2))
    if len(ids) <= 10:
        return pairs, []
    index = {sid: i for i, sid in enumerate(source_ids)}
    count = len(source_ids)
    # Estimate no camera pose here. The row stride is a search hint only.
    stride = max(3, int(round(np.sqrt(count))))
    prior = {frozenset((edge['source'], edge['target'])) for edge in other_edges}
    primary, reserve = [], []
    for a, b in pairs:
        delta = abs(index[a] - index[b])
        distance = min(delta, count - delta)
        if distance <= 2 or abs(distance - stride) <= 1 or frozenset((a, b)) in prior:
            primary.append((a, b))
        else:
            reserve.append((a, b))
    return primary, reserve
