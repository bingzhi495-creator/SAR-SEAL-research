import unittest
import numpy as np
from measure_fraction import local, shares


class FractionTests(unittest.TestCase):
    def test_coherent_fraction_cancels_channel_gain(self):
        p=np.ones((1,2,13,4))
        p[:,:,:5,1]*=4
        p[:,1,:5,1]*=2
        vals,cap=shares(p)
        scaled,_=shares(p*np.array([8., .17])[None,:,None,None])
        np.testing.assert_allclose(vals,scaled,atol=1e-12)
        self.assertAlmostEqual(vals[0,0,0],5*np.log10(32))
        self.assertAlmostEqual(vals[0,0,1],10*np.log10(2))
        self.assertLessEqual(cap,1)

    def test_one_bright_cell_does_not_define_a_local_median(self):
        p=np.zeros((2,2,13))
        p[:,:,0]=100
        np.testing.assert_array_equal(local(p),np.zeros((2,2)))


if __name__=="__main__":
    unittest.main()
