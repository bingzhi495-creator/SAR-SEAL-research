import unittest
import numpy as np
from study import local_masks


class Masks(unittest.TestCase):
    def test_rotated_and_real_share_valid_support(self):
        calls=np.array([[1.,0.,0.],[1.,0.,0.],[1.,0.,0.]])
        m={"same":np.array([[7.,1.,0.],[9.,1.,0.],[np.nan,0.,0.]]),
           "opposite":np.array([[16.,1.,0.],[7.,1.,0.],[16.,1.,0.]]),
           "opposite_rotated":np.array([[7.,1.,0.],[16.,1.,0.],[np.nan,0.,0.]])}
        # In the real reader non-admitted rows have no finite measurement.
        m["opposite"][2]=np.nan
        out=local_masks(m,np.array([True,True,False]),calls,.7)
        np.testing.assert_array_equal(out["opposite"][0],[True,False,False])
        np.testing.assert_array_equal(out["same_or_opposite"][0],[True,True,False])
        np.testing.assert_array_equal(out["same_or_opposite_rotated"][1],[0.,1.,0.])


if __name__=="__main__":
    unittest.main()
