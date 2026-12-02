import unittest
import numpy as np
from support import neighborhoods, count_levels


class SupportTests(unittest.TestCase):
    def test_neighborhoods_have_fixed_13_distinct_points_and_center(self):
        for ratio, cross, cardinal in ((0.5, 10, 40), (1, 20, 80), (2, 40, 160)):
            positions = neighborhoods(ratio)
            np.testing.assert_array_equal(positions[0], [0,0])
            self.assertEqual(len(np.unique(positions,axis=0)),13)
            self.assertEqual(np.max(np.abs(positions[1:5]))*20,cross)
            self.assertEqual(np.max(np.abs(positions[5:]))*20,cardinal)

    def test_count_levels_separates_point_and_aggregate_support(self):
        records=np.array([[[True,True,False],[True,False,False]],
                          [[True,True,True],[False,False,False]]])
        self.assertEqual(count_levels(records[:,:,0].all(axis=1), (1,)), {"1":1})
        self.assertEqual(count_levels(records[:,0,:], (64,128,256)), {"64":2,"128":2,"256":1})


if __name__ == "__main__":
    unittest.main()
