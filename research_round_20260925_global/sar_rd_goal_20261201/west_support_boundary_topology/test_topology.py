"""Verify marginal-preserving angular controls and observation-mask nesting."""
import numpy as np
from topology import describe, LAYOUT

def test_geometry_signatures():
    base = np.ones((2,2,4,16),dtype=bool)
    base[:,0,:,:4] = False
    base[:,1] = base[:,0]
    base[:,1,:,4:8] = False
    feat,ready = describe(base)
    np.testing.assert_array_equal(ready,[True,True])
    np.testing.assert_allclose(feat[:,:8],.25)
    np.testing.assert_allclose(feat[:,8:14],3./16.)
    np.testing.assert_allclose(feat[:,14:],-1./16.)
    feat,ready=describe(np.ones_like(base))
    assert not ready.any() and not feat.any()
    assert LAYOUT.shape==(4,16,2)

if __name__=="__main__":
    test_geometry_signatures()
