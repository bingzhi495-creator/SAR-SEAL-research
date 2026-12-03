import unittest

import numpy as np

from profiles import features, ridge_out_of_fold, swap_shapes


class ProfileChecks(unittest.TestCase):
    def test_time_shape_ignores_receiver_gain(self):
        late = np.array([[1.,2.,4.,8.],[8.,4.,2.,1.]])
        x = features(late,np.array([100.,200.]),np.array([-.3,-.15,.15,.3]))
        y = features(4.*late,np.array([100.,200.]),np.array([-.3,-.15,.15,.3]))
        np.testing.assert_allclose(x[:,-2:],y[:,-2:])
        self.assertGreater(x[0,-2],0)
        self.assertLess(x[1,-2],0)

    def test_heldout_targets_never_enter_their_fit(self):
        y=np.arange(20,dtype=float)
        blocks=np.arange(len(y))%4
        x=np.column_stack((y,y*y))
        base=ridge_out_of_fold(x,y,blocks)
        changed=y.copy()
        changed[blocks==1]+=5000
        updated=ridge_out_of_fold(x,changed,blocks)
        np.testing.assert_allclose(base[blocks==1],updated[blocks==1])

    def test_shuffle_respects_fold_and_range_stratum(self):
        data=np.arange(8).reshape(4,2)
        swapped=swap_shapes(data,np.array([901100.,901200.,913100.,913200.]),np.array([0,0,1,1]))
        np.testing.assert_array_equal(swapped,data[[1,0,3,2]])


if __name__=="__main__":
    unittest.main()

