"""Check direct K survival and the effect of time-domain training-line selection."""
import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln
from cfar import k_negative_log_survival,estimate,reference_mask

def test_k_power():
    for v in (.2,1.,2.,12.):
        for t in (.1,2.,12.):
            reference=quad(lambda x: np.exp(-t/x+(v-1)*np.log(x)-v*x+v*np.log(v)-gammaln(v)),
                           0.,np.inf,epsabs=1e-11,epsrel=1e-9)[0]
            np.testing.assert_allclose(k_negative_log_survival(np.array([t]),np.array([v])),
                                       -np.log(reference),rtol=1e-9)
    np.testing.assert_allclose(k_negative_log_survival(np.array([3.]),np.array([np.inf])),[3.])

def test_gain_and_excision():
    rng=np.random.default_rng(15)
    y=rng.normal(size=(2,128,97))+1j*rng.normal(size=(2,128,97))
    y[0,:,64]+=50*np.exp(2j*np.pi*.07*np.arange(128))
    mask,_=reference_mask(y)
    assert not mask[0,64]
    original,n=estimate(y)
    altered,m=estimate((2.-4j)*y)
    np.testing.assert_allclose(original,altered,rtol=1e-10,atol=1e-10)
    np.testing.assert_array_equal(n,m)

if __name__=="__main__":
    test_k_power()
    test_gain_and_excision()
