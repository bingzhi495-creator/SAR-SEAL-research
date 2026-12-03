"""Synthetic checks on fixed classical scaling and permutation controls."""
import numpy as np
from classical_mix import calibrate,normalize,donor


def test_score_coordinates():
    scores=np.arange(1.,201.)[:,None]+np.array([0.,2.,4.,6.,8.])
    scalers=calibrate(scores)
    standard=normalize(scores,scalers)
    assert (np.diff(standard,axis=0)>=0).all()
    np.testing.assert_allclose(normalize(np.array([np.median(scores,axis=0)]),scalers)[0,:2],0.)
    raw=np.array([-2.3,-2.18,-2.21,-1.3,-1.15,-.8])
    value=np.arange(len(raw),dtype=float)
    perm=donor(raw,value,20200824,223)
    for key in np.unique(np.floor(raw/.5)):
        where=np.floor(raw/.5)==key
        np.testing.assert_array_equal(np.sort(perm[where]),np.sort(value[where]))
        if where.sum()>1:
            assert not (perm[where]==value[where]).any()


if __name__=="__main__":
    test_score_coordinates()
