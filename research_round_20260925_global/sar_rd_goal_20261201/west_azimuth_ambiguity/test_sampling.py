"""Check alignment and common-sample support before comparing two directions."""
import unittest

import numpy as np

from sample import describe, parent_centers


class AmbiguityComparison(unittest.TestCase):
    def test_longitudinal_and_control_locations_share_nominal_distance(self):
        where = parent_centers(np.array([[200, 300]]), np.array([[3000., 4000.]]))
        np.testing.assert_array_equal(where[0, 0], [[0, 450], [400, 150]])
        np.testing.assert_array_equal(where[0, 1], [[50, 100], [350, 500]])

    def test_unmatched_bright_pixel_never_counts(self):
        field = np.zeros((1, 2, 2, 32), dtype=np.float32)
        support = np.ones(field.shape, dtype=bool)
        field[0, 0, 0, 0] = 1000.
        support[0, 1, 0, 0] = False
        measurements, ready, count = describe(field, support, np.array([0.], dtype=np.float32))
        np.testing.assert_array_equal(measurements, np.zeros((1, 2, 2)))
        np.testing.assert_array_equal(count, [[31, 32]])
        self.assertTrue(ready[0])


if __name__ == "__main__":
    unittest.main()
