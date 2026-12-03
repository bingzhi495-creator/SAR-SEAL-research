"""Support, marginal and capacity controls for the incidence score perturbation."""
import numpy as np
from incidence_rule import scramble, selected


def check_geometry_donor():
    points=np.column_stack((np.arange(300,dtype=float),np.zeros(300)))
    score=np.ones(300)
    x=np.r_[np.arange(295,dtype=float),np.full(5,np.nan)]
    bands=np.repeat(np.array([0,1,2],dtype=int),100)
    other,note=scramble(x,points,bands,score)
    np.testing.assert_array_equal(np.isfinite(x),np.isfinite(other))
    for zone in range(3):
        keep=(zone==bands)&np.isfinite(x)
        np.testing.assert_array_equal(np.sort(x[keep]),np.sort(other[keep]))
    assert note["candidates_moved"]==295
    assert note["median_donor_distance_m"]>=4


def check_ties():
    records=[dict(strength=d,cal_strict=dict(tp=2,fp=0)) for d in [-1.,-.5,0.,.5,1.]]
    assert selected(records,"cal_strict")["strength"]==0.


if __name__=="__main__":
    check_geometry_donor()
    check_ties()
    print("Geometry donor support and strata marginals, and zero-amplitude ties, passed.")

