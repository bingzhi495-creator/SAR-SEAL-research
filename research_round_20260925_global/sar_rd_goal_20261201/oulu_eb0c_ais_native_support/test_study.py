import unittest
import numpy as np

from study import fold, interpolate


class LocationTests(unittest.TestCase):
    def test_actual_bracket_requires_both_sides(self):
        a=np.asarray([1.,2.])
        b=np.asarray([3.,4.])
        np.testing.assert_array_equal(interpolate((1.,3.,a,b)),[1.5,2.5])
        self.assertIsNone(interpolate((1.,16.,a,b)))

    def test_periodic_frequency_observed_at_signed_branch(self):
        np.testing.assert_allclose(fold(np.array([-150.,-60.,50.,170.]),100.),[-50.,40.,-50.,-30.])


if __name__ == "__main__":
    unittest.main()

