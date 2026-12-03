"""Exhaustive finite controls for the reference-credit and threshold bounds."""
from itertools import combinations
from types import SimpleNamespace

import numpy as np

from role_gap import (
    NONS, ORIGINAL_HIGH, choose_bound, necessary_threshold, no_close_capacity, pool_rank,
)


def check_subsets():
    for size in range(1,8):
        for k in range(size+1):
            for cap in range(size+1):
                marked=set(range(cap))
                counts=[len(marked.intersection(rows)) for rows in combinations(range(size),k)]
                assert choose_bound(size,k,cap)==[min(counts),max(counts)]


def check_threshold():
    raw = np.array([-2.25,-1.5,-1.25,-.5],dtype=np.float32)
    known = SimpleNamespace(scores=raw,roles=np.full(len(raw),NONS),target={NONS:3})
    chosen = necessary_threshold([known],.5,1,ORIGINAL_HIGH)
    assert chosen == np.nextafter(-2.,np.inf)
    low = np.maximum(ORIGINAL_HIGH,raw-.5).astype(float)
    min_left = lambda cut: min(sum(low[list(rows)]>=cut) for rows in combinations(range(len(raw)),3))
    assert min_left(np.nextafter(chosen,-np.inf))==2 and min_left(chosen)==1


def check_geometry():
    positions = np.stack([np.arange(7,dtype=float),np.zeros(7)],axis=1)
    assert no_close_capacity(positions,1.)==(4,6)
    assert no_close_capacity(positions,2.)==(3,11)
    # Hand-enumerated separated subsets independently validate the optimizer.
    for radius in (1.,2.,3.):
        capacity=max(
            len(rows) for k in range(8) for rows in combinations(range(7),k)
            if all(j-i>radius for i,j in combinations(rows,2)))
        assert no_close_capacity(positions,radius)[0]==capacity


def check_pool():
    def row(e, tp, u, n):
        return dict(explicit_false_lower=e,known_ship_hits_upper=tp,
                    all_distinct_unknown_hits_upper=u,ignored_as_distinct_hits_upper=0,
                    duplicate_as_distinct_hits_upper=0,parent_ship_reference_count=n)
    r=pool_rank({"day_1":row(1,3,4,10),"day_2":row(0,5,3,10)})
    assert r["known_ship_hits_upper"]==8 and r["known_ship_misses_lower"]==12
    np.testing.assert_allclose(r["hopeful_new_reference_recall_upper"],15/27)


if __name__=="__main__":
    check_subsets()
    check_threshold()
    check_geometry()
    check_pool()
    print("Subset sharpness, tied cutoff, packing, and optimistic recall controls passed.")

