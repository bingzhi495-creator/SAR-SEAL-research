import unittest
import numpy as np

from study import quantize, strata


class SharedPolicyTest(unittest.TestCase):
    def test_quantization_includes_ties_and_preserves_missing(self):
        x = np.array([[0., 1.], [1., np.nan], [2., 1.], [3., 1.]])
        q = quantize(x, 2)
        np.testing.assert_array_equal(q[:,0], [0.,0.,1.,1.])
        self.assertTrue(np.isnan(q[1,1]))
        self.assertEqual(q[0,1],q[3,1])

    def test_common_policy_removes_only_date_dimension(self):
        scores = np.array([[2., 4.], [3., 7.], [2., np.nan], [1., 4.]])
        days = np.array(["a","b","b","a"])
        self.assertNotEqual(strata(scores,days,2.,False)[0],strata(scores,days,2.,False)[1])
        shared = strata(scores,days,2.,True)
        self.assertEqual(shared[0],shared[1])
        self.assertNotEqual(shared[0],shared[2])
        self.assertNotEqual(shared[0],shared[3])
