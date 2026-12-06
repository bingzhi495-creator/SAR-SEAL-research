import unittest

import numpy as np

from study import make_readouts, same_side_pairs


class TestFactorControls(unittest.TestCase):
    def test_same_side_and_distance_are_required(self):
        rc = np.array([[0,0],[0,1],[0,2],[1,1],[1,2]])
        ids = np.full(5,7)
        z = np.array([-.1,1.,-.61,.09,.7])
        d = np.array([14,14,19,43,44])
        pairs, stats = same_side_pairs(rc,ids,z,d,{7: 21})
        self.assertEqual(pairs,{21: [(2,0),(4,3)]})
        self.assertEqual(stats["identities_both_sides"],1)

    def test_counterfactual_changes_first_input_and_margin_together(self):
        far = np.array([3.,2.,5.])
        near = np.array([4.,7.,8.])
        with self.assertRaises(ValueError):
            make_readouts(far,1.,near,-.2)
        a,b,c,d = make_readouts(far,-1.,near,-.2)
        np.testing.assert_equal(c[0],[4.,2.,5.])
        np.testing.assert_equal(d[0],[3.,7.,8.])
        self.assertEqual((a[1],b[1],c[1],d[1]),(-1.,-.2,-.2,-1.))


if __name__ == "__main__":
    unittest.main()
