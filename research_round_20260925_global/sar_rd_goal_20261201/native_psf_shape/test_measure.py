import unittest
import numpy as np
from measure import CLOUD, half_width, shape, hann_half_frequency


class PointResponseTests(unittest.TestCase):
    def test_half_power_crossing_between_samples(self):
        x=np.arange(-4,5,dtype=float)
        v=np.maximum(0.,1-abs(x)/5)
        self.assertAlmostEqual(half_width(v,x),5.)

    def test_single_supported_axis(self):
        axis=(CLOUD[:,1]==0)&(abs(CLOUD[:,0])<=20)
        count,edge,angle,ratio=shape(axis.astype("f8"),[1,0])
        self.assertEqual(count,3)
        self.assertFalse(edge)
        self.assertAlmostEqual(angle,0.)
        self.assertAlmostEqual(ratio,0.)

    def test_single_cell_has_no_orientation(self):
        core=(CLOUD==0).all(axis=1)
        self.assertEqual(shape(core.astype("f8"),[1,0]),(1,False,None,None))

    def test_hann_width_compresses_with_real_aperture(self):
        f=hann_half_frequency(64)/hann_half_frequency(256)
        self.assertTrue(4.04 < f < 4.06)


if __name__=="__main__":
    unittest.main()
