import unittest

import numpy as np

import study


class TrackTests(unittest.TestCase):
    def test_linear_path_beats_wrong_chronology(self):
        x = np.zeros((1,4,25))
        x[0,np.arange(4),10+2*np.arange(4)] = 12
        np.testing.assert_allclose(study.crossfit(x,study.ALL),[12])
        np.testing.assert_allclose(study.crossfit(x,study.FIXED),[0])
        self.assertLess(study.crossfit(x[:,(0,2,1,3)],study.ALL)[0],12)
        np.testing.assert_array_equal(study.crossfit(x,study.ALL),study.crossfit(x[:,::-1],study.ALL))

    def test_fixed_and_spectral_shapes(self):
        r = study.load("west_joshi_rd_cfar_baseline/cfar.py")
        rng = np.random.default_rng(60)
        x = rng.normal(size=(2,128,97))+1j*rng.normal(size=(2,128,97))
        y = study.physical_readout(r,x)
        self.assertEqual(y.shape,(2,6))
        np.testing.assert_allclose(y,study.physical_readout(r,3j*x),atol=1e-12)


if __name__=="__main__":
    unittest.main()
