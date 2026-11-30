"""Match stars using several rotation-invariant patterns around each centroid."""
from itertools import combinations
import numpy as np
from scipy.spatial import cKDTree


_TRIPLETS = np.asarray(list(combinations(range(7), 3)))
_TRIANGLE_EDGES = np.triu_indices(3, k=1)
_PATTERNS_PER_STAR = len(_TRIPLETS)


def patterns(rays):
    distance, neighbors = cKDTree(rays).query(rays, k=8)
    local = rays[neighbors[:, 1:][:, _TRIPLETS]]
    start, end = _TRIANGLE_EDGES
    edges = np.linalg.norm(local[:, :, start] - local[:, :, end], axis=3)
    descriptors = np.concatenate([distance[:, 1:][:, _TRIPLETS], edges], axis=2)
    # Keep chirality. A reflected layout can have the same six distances.
    radial = np.cross(local[:, :, 0] - rays[:, None], local[:, :, 1] - rays[:, None])
    orientation = np.sign(np.einsum('nd,nkd->nk', rays, radial))
    descriptors[:, :, -1] *= orientation
    return cKDTree(descriptors.reshape(-1, 6))


def _partners(source, target):
    distance, neighbors = target.query(source.data, k=2)
    stars = neighbors // _PATTERNS_PER_STAR
    unambiguous = ((stars[:, 0] != stars[:, 1]) & (distance[:, 0] < .0025)
                   & (distance[:, 0] < .78 * distance[:, 1]))
    source_ids = np.flatnonzero(unambiguous) // _PATTERNS_PER_STAR
    target_ids = stars[unambiguous, 0]
    # Count integer pairs directly. Sorting two-column records and visiting
    # each match in Python is expensive on dense star fields.
    target_count = target.n // _PATTERNS_PER_STAR
    pairs, counts = np.unique(source_ids * target_count + target_ids, return_counts=True)
    a, b = np.divmod(pairs, target_count)
    winners = np.full(source.n // _PATTERNS_PER_STAR, -1, dtype=np.intp)
    strengths = np.zeros_like(winners)
    np.maximum.at(strengths, a, counts)
    best = (counts >= 2) & (counts == strengths[a])
    unique = np.bincount(a[best], minlength=len(winners)) == 1
    selected = best & unique[a]
    winners[a[selected]] = b[selected]
    return winners


def mutual_partners(first, second):
    forward = _partners(first, second)
    reverse = _partners(second, first)
    a = np.flatnonzero(forward >= 0)
    a = a[reverse[forward[a]] == a]
    return np.c_[a, forward[a]]
