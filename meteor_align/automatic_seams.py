"""Bounded graph-cut seam moves, preserving explicit foreground ownership."""
import numpy as np
import cv2


def optimize(images,valid,owner,locked=None):
    result=owner.copy();h,w=result.shape
    locked=np.zeros((h,w),bool) if locked is None else locked
    pairs=set()
    for a,b in ((result[:,:-1],result[:,1:]),(result[:-1],result[1:])):
        mask=(a>=0)&(b>=0)&(a!=b)
        pairs.update(tuple(sorted(map(int,p))) for p in np.unique(np.stack([a[mask],b[mask]],1),axis=0))
    changed=0;accepted=0;failed=0;kernel=np.ones((9,9),np.uint8)
    for a,b in sorted(pairs):
        boundary=(cv2.dilate((result==a).astype(np.uint8),kernel)>0)&(cv2.dilate((result==b).astype(np.uint8),kernel)>0)
        corridor=boundary&~locked&valid[a]&valid[b]&((result==a)|(result==b))
        if corridor.sum()<16:continue
        ys,xs=np.nonzero(boundary);y0=max(0,ys.min()-6);y1=min(h,ys.max()+7);x0=max(0,xs.min()-6);x1=min(w,xs.max()+7)
        region=np.s_[y0:y1,x0:x1];move=corridor[region];old=result[region].copy()
        masks=[cv2.UMat(np.uint8(((old==s)|move)&valid[s][region])*255) for s in (a,b)]
        pictures=[np.ascontiguousarray(images[s][region]/257,dtype=np.float32) for s in (a,b)]
        try:cv2.detail_GraphCutSeamFinder('COST_COLOR_GRAD').find(pictures,[(0,0),(0,0)],masks)
        except cv2.error:failed+=1;continue
        ma=masks[0].get()>0;mb=masks[1].get()>0;candidate=old.copy()
        candidate[move&ma&~mb]=a;candidate[move&mb&~ma]=b
        # Evaluate colour disagreement at both old/new cuts; reject worse cuts.
        mismatch=np.mean(abs(pictures[0]-pictures[1]),2)
        gray=(pictures[0].mean(2)+pictures[1].mean(2))*.5
        salience=np.hypot(cv2.Sobel(gray,cv2.CV_32F,1,0),cv2.Sobel(gray,cv2.CV_32F,0,1))
        energy=1+mismatch+salience*.5
        def cost(labels):
            edge=np.zeros(labels.shape,bool)
            edge[:,:-1]|=((labels[:,:-1]==a)&(labels[:,1:]==b))|((labels[:,:-1]==b)&(labels[:,1:]==a))
            edge[:-1]|=((labels[:-1]==a)&(labels[1:]==b))|((labels[:-1]==b)&(labels[1:]==a))
            return float(energy[edge].sum())
        count=int((candidate!=old).sum())
        if count and cost(candidate)<cost(old):
            result[region]=candidate;changed+=count;accepted+=1
    assert np.array_equal(result[locked],owner[locked])
    return result,dict(pairs=len(pairs),accepted_pairs=accepted,changed_pixels=changed,failed_pairs=failed,
                       method='bounded colour-gradient graph cut; manual protection retained')

# Strong disagreements matter only where two independently supported
# terrain samples meet. Keep the older shared plan as the render fallback.
_TERRAIN_BAND = np.ones((9, 9), np.uint8)
_TERRAIN_NEIGHBORS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
TERRAIN_EDGE_MIN = .25
TERRAIN_MATTE_MIN = .99


def _gradient(gray):
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    return np.hypot(dx, dy) / 8


def _cut_terrain_pair(owner, a, move, mismatch, gradient):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, maximum_flow

    y, x = np.nonzero(move)
    count = len(y)
    source, sink = count, count + 1
    nodes = np.arange(count)
    index = np.full(owner.shape, -1, np.int32)
    index[y, x] = nodes
    from_source = np.where(owner[y, x] == a, 20, 0)
    to_sink = 20 - from_source
    rows, cols, costs = [], [], []
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        yy, xx = y + dy, x + dx
        neighbors = index[yy, xx]
        mean_mismatch = (mismatch[y, x] + mismatch[yy, xx]) * .5
        detail = np.maximum(gradient[y, x], gradient[yy, xx])
        weight = .04 + mean_mismatch + 3 * detail * np.minimum(mean_mismatch / .08, 1)
        weight = np.rint(weight * 1000).astype(np.int32)
        movable = neighbors >= 0
        rows.append(nodes[movable])
        cols.append(neighbors[movable])
        costs.append(weight[movable])
        fixed_a = ~movable & (owner[yy, xx] == a)
        fixed_b = ~movable & ~fixed_a
        from_source[fixed_a] += weight[fixed_a]
        to_sink[fixed_b] += weight[fixed_b]
    rows.extend((np.full(count, source), nodes))
    cols.extend((nodes, np.full(count, sink)))
    costs.extend((from_source, to_sink))
    capacities = coo_matrix((np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols))),
                            shape=(count + 2, count + 2)).tocsr()
    capacities.eliminate_zeros()
    residual = capacities - maximum_flow(capacities, source, sink).flow
    residual.eliminate_zeros()
    reachable = breadth_first_order(residual, source, return_predecessors=False)
    label_a = np.zeros(count + 2, bool)
    label_a[reachable] = True
    return y, x, label_a[:count]


def terrain_candidates(images, support, owner, alpha, protected):
    """Propose local two-source moves on the proxy. The renderer verifies support."""
    candidates = np.full_like(owner, -1)
    conflict = np.zeros(owner.shape, bool)
    eligible = ~protected & (alpha >= TERRAIN_MATTE_MIN)
    pairs = set()
    for first, second in ((owner[:, :-1], owner[:, 1:]), (owner[:-1], owner[1:])):
        seam = (first >= 0) & (second >= 0) & (first != second)
        pairs.update(tuple(sorted(map(int, pair))) for pair in
                     np.unique(np.stack([first[seam], second[seam]], axis=1), axis=0))
    for a, b in sorted(pairs):
        own_a, own_b = owner == a, owner == b
        pair = own_a | own_b
        interior = cv2.erode(pair.astype(np.uint8), _TERRAIN_NEIGHBORS,
                             borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        band_a = cv2.dilate(own_a.astype(np.uint8), _TERRAIN_BAND) > 0
        band_b = cv2.dilate(own_b.astype(np.uint8), _TERRAIN_BAND) > 0
        allowed = eligible & interior & band_a & band_b & support[a] & support[b]
        if not allowed.any():
            continue
        y, x = np.nonzero(allowed)
        # The cut samples fixed neighbours, whose gradients need their own halo.
        h, w = owner.shape
        region = np.s_[max(0, y.min()-2):min(h, y.max()+3), max(0, x.min()-2):min(w, x.max()+3)]
        old = owner[region]
        left, right = images[a][region], images[b][region]
        gray_a, gray_b = left.mean(axis=2) / 65535, right.mean(axis=2) / 65535
        mismatch = np.mean(np.abs(left - right), axis=2) / 65535
        gradient = np.maximum(_gradient(gray_a), _gradient(gray_b))
        risk = allowed[region] & (mismatch >= .12) & (gradient > .06)
        risk &= _gradient(gray_a - gray_b) >= .04
        if not risk.any():
            continue
        move = allowed[region] & (cv2.dilate(risk.astype(np.uint8), _TERRAIN_BAND) > 0)
        yy, xx, label_a = _cut_terrain_pair(old, a, move, mismatch, gradient)
        proposed = np.where(label_a, a, b)
        changed = proposed != old[yy, xx]
        y, x, proposed = yy[changed], xx[changed], proposed[changed]
        target = candidates[region]
        overlap = conflict[region]
        overlap[y, x] |= target[y, x] >= 0
        target[y, x] = proposed
    candidates[conflict] = -1
    return _exclude_incompatible_neighbors(owner, candidates)


def _exclude_incompatible_neighbors(owner, candidates):
    # Separate cuts can both move neighbouring A cells, one to B and one
    # to C. Reject both moves before they introduce a new B/C seam.
    conflict = np.zeros(owner.shape, bool)
    for first, second in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
        left, right = candidates[first], candidates[second]
        different_pairs = (owner[first] != right) | (owner[second] != left)
        incompatible = (left >= 0) & (right >= 0) & (left != right) & different_pairs
        conflict[first] |= incompatible
        conflict[second] |= incompatible
    candidates[conflict] = -1
    return candidates


def reject_detail_components(owner, candidates, unsafe):
    """Return whole local cuts to the previous owner when a source has fine detail."""
    rejected = np.zeros(owner.shape, bool)
    if not unsafe.any():
        return rejected
    # Include nearby changes of the same pair so the seam does not retain
    # an isolated changed label beside a region we are restoring.
    neighborhood = np.ones((7, 7), np.uint8)
    pairs = np.sort(np.stack((owner[unsafe], candidates[unsafe]), axis=1), axis=1)
    for a, b in np.unique(pairs, axis=0):
        move = ((owner == a) & (candidates == b)) | ((owner == b) & (candidates == a))
        _, groups = cv2.connectedComponents(cv2.dilate(move.astype(np.uint8), neighborhood))
        rejected |= move & np.isin(groups, np.unique(groups[move & unsafe]))
    return rejected
