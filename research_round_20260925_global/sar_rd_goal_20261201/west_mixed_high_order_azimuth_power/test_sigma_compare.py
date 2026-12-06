import unittest

import numpy as np

from sigma_compare import compare_calibrations


class CalibrationComparisonTest(unittest.TestCase):
    def test_uses_only_common_finite_positions_for_both_fields(self):
        dn = np.array([2.0, 4.0, np.nan, 8.0])
        sigma = np.array([1.0, np.nan, 3.0, 6.0])
        left, right = compare_calibrations(dn, sigma)
        np.testing.assert_array_equal(left, [2.0, np.nan, np.nan, 8.0])
        np.testing.assert_array_equal(right, [1.0, np.nan, np.nan, 6.0])
        np.testing.assert_array_equal(dn, [2.0, 4.0, np.nan, 8.0])

    def test_rejects_mismatched_physical_sample_grid(self):
        with self.assertRaises(ValueError):
            compare_calibrations(np.ones((2, 3)), np.ones((3, 2)))


if __name__ == "__main__":
    unittest.main()
