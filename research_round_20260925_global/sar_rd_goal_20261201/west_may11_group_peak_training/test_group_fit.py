import unittest

import numpy as np

from study import controls


class GroupControlTest(unittest.TestCase):
    def test_distinct_reference_and_side_constraints(self):
        pool={
            11: [(np.array([11.,1.]),-.5),(np.array([11.,2.]),.2)],
            12: [(np.array([12.,1.]),-.4)],
            13: [(np.array([13.,1.]),.3)],
        }
        x,d=controls(pool,np.array([-.52,-.39,.23]))
        self.assertEqual(len(set(x[:,0])),3)
        np.testing.assert_array_equal(x[:,0],[11.,12.,13.])
        np.testing.assert_allclose(d,[.02,.01,.07])

    def test_does_not_match_across_original_threshold(self):
        pool={1: [(np.ones(2),-.2)],2: [(np.ones(2),-.4)]}
        with self.assertRaises(ValueError):
            controls(pool,np.array([-.24,.3]))


if __name__=="__main__":
    unittest.main()
