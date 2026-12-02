import unittest
import numpy as np
from measure import fractions, metrics


class FractionTests(unittest.TestCase):
    def test_bounds_and_gain_invariance(self):
        values = np.array([[40., 2., 1.], [16., 1., 1.], [8., 2., .8]])
        one = metrics(values,64,np.arange(3))
        two = metrics(values*15.,64,np.arange(3))
        np.testing.assert_allclose(list(one.values()),list(two.values()),atol=1e-14)
        self.assertTrue(np.all(fractions(values,64)<=1))
        self.assertGreater(one["phase_fraction_local_excess_db"],one["reverse_fraction_local_excess_db"])


if __name__=="__main__":
    unittest.main()
