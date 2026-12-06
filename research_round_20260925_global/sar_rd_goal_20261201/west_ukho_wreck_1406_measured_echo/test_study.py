import unittest
import numpy as np

from study import peak, admits


class ComparablePeakTest(unittest.TestCase):
    def test_no_extra_finite_cells_affect_matched_readout(self):
        x = np.array([100.,2.,9.,np.nan])
        mask = np.array([False,True,True,False])
        self.assertEqual(peak(x,mask),(2,3.5))
        self.assertEqual(peak(np.array([-100.,2.,9.,70.]),mask),(2,3.5))

    def test_fixed_minimum_support_tie_and_insufficient(self):
        xx = np.arange(10,dtype=float)
        self.assertTrue(admits(np.ones(10,dtype=bool),xx<9))
        self.assertFalse(admits(np.ones(10,dtype=bool),xx<8))
        self.assertEqual(peak(np.ones(10),xx<9),(0,0.))


if __name__=="__main__":
    unittest.main()
