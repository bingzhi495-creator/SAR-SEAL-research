import unittest
import numpy as np
from patches import R2, morph, radial_scramble


class SpatialFeatureTests(unittest.TestCase):
    def test_rotation_and_scale_of_polarized_power(self):
        p=np.ones((1,2,9,9))
        p[:,:,4,3:7]=10
        orig=morph(p.reshape(1,2,81))
        turned=np.rot90(p,k=1,axes=(-1,-2)).reshape(1,2,81)
        np.testing.assert_allclose(morph(turned*np.array([3.,4.])[None,:,None]),orig,atol=1e-12)
        self.assertGreater(orig[0,3],.8)

    def test_scramble_keeps_every_radial_power_multiset(self):
        p=np.arange(1.,1+3*2*81).reshape(3,2,81)
        q=radial_scramble(p)
        for radius in np.unique(R2):
            np.testing.assert_array_equal(np.sort(p[:,:,R2==radius],axis=2),
                                          np.sort(q[:,:,R2==radius],axis=2))
        self.assertTrue(np.any(p!=q))


if __name__=="__main__":
    unittest.main()
