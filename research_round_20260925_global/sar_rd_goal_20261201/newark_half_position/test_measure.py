import unittest
import numpy as np
from measure import cross_score,rank_values


class SpatialTransferTests(unittest.TestCase):
    def test_identical_peak_validated_in_both_halves(self):
        xyz=np.array([[0.,0.],[0.,24.],[0.,48.]])
        geo=np.array([0.,576.,2304.])
        out=cross_score([1.,6.,2.],[3.,9.,1.],xyz,geo,np.arange(3))
        self.assertEqual(out,(1.,1.,0.,1))

    def test_disjoint_peak_uses_held_half_and_breaks_ties_by_distance(self):
        xyz=np.array([[0.,0.],[0.,24.],[0.,48.]])
        geo=np.array([0.,576.,2304.])
        out=cross_score([9.,1.,3.],[1.,9.,3.],xyz,geo,np.arange(3))
        self.assertEqual(out,(0.,0.,24.,2))
        self.assertEqual(rank_values([2.,2.,2.]).tolist(),[.5,.5,.5])


if __name__=="__main__":
    unittest.main()
