"""Check empirical comparison, tie handling and equal-support placebo."""
import numpy as np

from empirical import empirical_exceedance, phase_penalty, SAME, SHIFT, BROAD


def test_reference_rank():
    guard = np.ones((1,2,128,6))
    target = np.ones((1,2,128,3))
    target[:,:,13,:]=80
    guard[:,:,11:16,:]=120
    joined=empirical_exceedance(target,guard,SAME)
    shifted=empirical_exceedance(target,guard,SHIFT)
    assert joined[0]==0 and shifted[0]==1./128.
    for which in (SAME,SHIFT,BROAD):
        assert np.all(which.shape==(128,5))
        np.testing.assert_array_equal(empirical_exceedance(target,guard,which),
                                      empirical_exceedance(target*17,guard*17,which))
    guard[0,0,:,0]=49
    asym = empirical_exceedance(target,guard,BROAD)
    np.testing.assert_array_equal(empirical_exceedance(target[:,::-1],guard[:,::-1],BROAD),asym)
    np.testing.assert_allclose(phase_penalty(np.array([0.,.4,.5,.75,1.]),.5,2.),[0.,0.,0.,.5,2.])


def test_scalar_ranks():
    rng = np.random.default_rng(167)
    target = rng.integers(0,8,size=(2,2,128,3))
    guard = rng.integers(0,8,size=(2,2,128,6))
    for layout in (SAME,SHIFT,BROAD):
        expected = []
        for candidate in range(len(target)):
            count = 0
            for half in range(2):
                for f in range(128):
                    reference = guard[candidate,1-half,layout[f],:].reshape(-1)
                    for power in target[candidate,half,f]:
                        rank = 1.+sum(1. if z>power else .5 if z==power else 0. for z in reference)
                        count += rank/31.<=.1
            expected.append(count/(2*128*3))
        np.testing.assert_array_equal(empirical_exceedance(target,guard,layout),expected)

if __name__ == "__main__":
    test_reference_rank()
    test_scalar_ranks()
