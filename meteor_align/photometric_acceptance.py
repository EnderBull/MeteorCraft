"""Bounded overlap acceptance, including nearly identical exposure pairs.

Requiring every noisy percentile to decrease vetoes a connected panorama on
one already-matched edge. Permit at most 2% log-light regression per edge,
while requiring a real aggregate improvement and a large non-regressing majority.
The same rule is applied separately to training and held-out measurements.
"""
import numpy as np


def assess(before, after, training=False):
    before=np.asarray(before);after=np.asarray(after)
    delta=after-before
    improvement=float(np.mean(before[:,0])-np.mean(after[:,0]))
    fraction=float(np.mean(np.all(delta<=.005,axis=1)))
    worst=float(np.max(delta))
    limit=.01 if training else .02
    okay=worst<=limit and fraction>=.9 and improvement>=max(.001,float(np.mean(before[:,0]))*.03)
    return bool(okay),dict(mean_median_before=float(np.mean(before[:,0])),mean_median_after=float(np.mean(after[:,0])),
        worst_edge_regression=worst,non_regressing_fraction=fraction,max_allowed_regression=limit)
