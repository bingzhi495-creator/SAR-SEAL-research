import unittest
import numpy as np
from audit import support_counts, uncertainty_masks, verify_support


class GeographyCases(unittest.TestCase):
    def test_water_cells_and_outer_grid_clip(self):
        mask=np.ones((3,3),bool)
        mask[1,0]=False
        cells=np.array([[0,0],[1,1],[2,2]])
        count=support_counts(mask,cells,1)
        np.testing.assert_array_equal(count,[3,8,4])
        verify_support(mask,cells,1,count)

    def test_area_half_discrete_thresholds_and_combination(self):
        ground=np.array([False,True,False,True])
        result=uncertainty_masks(ground,~ground,np.array([40,41,40,41]),
                                  np.array([220,221,221,220]))
        np.testing.assert_array_equal(result["weak9"],[True,False,True,False])
        np.testing.assert_array_equal(result["weak21"],[True,False,False,True])
        np.testing.assert_array_equal(result["land_and_weak21"],[False,False,False,True])
        np.testing.assert_array_equal(result["land_or_weak21"],[True,True,False,True])


if __name__=="__main__":
    unittest.main()

