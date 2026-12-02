import unittest
import numpy as np
from polar_maps import INNER,RADII,OPPOSITE,residual,overlap,shuffle,top_weights


class CoherentOverlapTests(unittest.TestCase):
    def test_concentric_brightness_has_no_angular_residual(self):
        base=np.stack((RADII+3., RADII*3.+1.))[None]
        np.testing.assert_array_equal(residual(base),np.zeros_like(base))

    def test_moving_only_one_polarity_lowers_cross_peak_rank(self):
        sig=np.zeros((1,len(INNER)))
        pos=np.flatnonzero((INNER==[0,2]).all(1))[0]
        sig[:,pos]=3
        both=residual(np.stack((sig,sig),axis=1))
        same=overlap(both[:,0],both[:,1])
        moved=overlap(both[:,0],both[:,1,OPPOSITE])
        self.assertGreater(same[0,2],moved[0,2])
        self.assertAlmostEqual(float(top_weights(sig,5).sum()),5.)

    def test_shuffle_keeps_one_channels_radial_multisets(self):
        v=np.arange(3*len(INNER)).reshape(3,-1)
        q=shuffle(v)
        for key in np.unique(RADII):
            np.testing.assert_array_equal(np.sort(v[:,RADII==key],axis=1),np.sort(q[:,RADII==key],axis=1))


if __name__=="__main__":
    unittest.main()
