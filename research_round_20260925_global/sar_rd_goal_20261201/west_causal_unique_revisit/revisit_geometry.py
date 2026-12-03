"""Candidate geometry for strict reciprocal historical associations."""
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree


def unique_lookup(current, history, radius):
    """Return each history index only when the two points have degree one."""
    edges = cKDTree(history).query_ball_point(current, radius)
    right = Counter(i for group in edges for i in group)
    return np.array([g[0] if len(g) == 1 and right[g[0]] == 1 else -1 for g in edges], dtype=int)


def penalties(current_xy, current_scores, history_xy, history_scores, cutoff):
    neighbors = cKDTree(history_xy).query_ball_point(current_xy, 200.)
    peak = np.array([history_scores[g].max() if len(g) else -np.inf for g in neighbors])
    prior = np.clip((peak - cutoff) / 1.25, 0., 1.)
    paired = unique_lookup(current_xy, history_xy, 50.)
    present = paired >= 0
    v = np.full(len(current_xy), -np.inf)
    v[present] = history_scores[paired[present]]
    local = np.clip((v - cutoff) / 1.25, 0., 1.)
    protected = np.where(current_scores > v + .5, 0., local)
    return np.column_stack((prior, local, protected)), present
