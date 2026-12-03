"""Geometry and one-to-one matching for time-bracketed civilian references."""
from bisect import bisect_left

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree, Delaunay, QhullError


EDGE_M = 183.


class Support:
    def __init__(self, parts):
        self.parts = [cKDTree(points) for points in parts]

    def query(self, positions):
        positions = np.asarray(positions, dtype=float).reshape(-1, 2)
        dist = np.full(len(positions), np.inf)
        retained = np.zeros(len(positions), dtype=bool)
        for tree in self.parts:
            dist = np.minimum(dist, tree.query(positions)[0])
            for i, nearby in enumerate(tree.query_ball_point(positions, EDGE_M)):
                if retained[i] or len(nearby) < 3:
                    continue
                corners = np.unique(tree.data[nearby] - positions[i], axis=0)
                if len(corners) < 3:
                    continue
                try:
                    mesh = Delaunay(corners)
                except QhullError:
                    continue
                where = int(mesh.find_simplex(np.zeros(2), tol=1e-10))
                if where < 0:
                    continue
                triangle = corners[mesh.simplices[where]]
                if np.max(np.linalg.norm(triangle - np.roll(triangle, 1, axis=0), axis=1)) <= EDGE_M:
                    retained[i] = True
        return retained, dist


def eligible(parts, positions):
    return Support(parts).query(positions)


def track_position(timed, t, limit):
    stamp = sorted(timed)
    j = bisect_left(stamp,t)
    if j < len(stamp) and stamp[j] == t:
        a = b = t
    elif 0 < j < len(stamp):
        a, b = stamp[j-1],stamp[j]
        if max(t-a,b-t) > limit:
            return None, "missing"
    else:
        return None, "missing"
    if len(timed[a]) != 1 or len(timed[b]) != 1:
        return None, "ambiguous"
    start, finish = np.asarray(next(iter(timed[a]))), np.asarray(next(iter(timed[b])))
    where = start if a==b else start+(finish-start)*((t-a)/(b-a))
    return tuple(where), "available"


def one_to_one(calls, refs, radius):
    edges = {}
    for g in np.unique(calls[:,0]):
        idx = np.flatnonzero(calls[:,0] == g)
        tree = cKDTree(calls[idx,1:])
        for i, sites in enumerate(refs.values()):
            if g not in sites:
                continue
            for col in idx[tree.query_ball_point(sites[g],radius)]:
                edges[i,int(col)] = np.linalg.norm(np.asarray(sites[g])-calls[col,1:])
    n = len(refs)
    candidate_cols = {c:j for j,c in enumerate(sorted({c for _,c in edges}))}
    m = len(candidate_cols)
    assignment = np.full((n,m+n),2.*(n+1))
    assignment[:,m:] = n+1.
    for (i,col),d in edges.items():
        assignment[i,candidate_cols[col]] = d/radius
    _, at = linear_sum_assignment(assignment)
    hits = int(np.count_nonzero(at < m))
    if m:
        verify = maximum_bipartite_matching(csr_matrix(assignment[:,:m] <= 1.),perm_type="column")
        assert hits == int(np.count_nonzero(verify >= 0))
    return dict(matches=hits, unmatched_references=n-hits, unassociated_alarms=len(calls)-hits)

