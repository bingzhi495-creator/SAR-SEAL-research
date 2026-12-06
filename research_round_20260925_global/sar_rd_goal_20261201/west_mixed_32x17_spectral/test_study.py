"""Check exact raw 32×17 support and overlap partition."""

import unittest

import numpy as np

from study import scopes, valid_samples


class Geometry:
    def valid(self, time, column):
        return (time >= 1) & (column <= 55)


class RawWindow(unittest.TestCase):
    def test_retain_the_real_center_and_reject_zero_or_missing_footprint(self):
        wave = np.full((100, 60), 2 + 4j, dtype=np.complex64)
        wave[:, 28] = 0.
        admitted, measured = valid_samples(wave, Geometry(), np.array([16, 45, 45, 45]),
                                          np.array([14, 14, 30, 52]), 32, 17)
        np.testing.assert_array_equal(admitted, [1])
        np.testing.assert_array_equal(measured[0], wave[29:61, 6:23])

    def test_new_support_is_exact_set_difference(self):
        selection = {'margin32': np.array([0, 5, -np.inf, -np.inf]),
                     'strict64': np.array([False, True, True, False])}
        marks = scopes(selection)
        np.testing.assert_array_equal(marks['32_without_64x33'], [True, False, False, False])
        np.testing.assert_array_equal(marks['common_32_and_64x33'], [False, True, False, False])
        np.testing.assert_array_equal(marks['64x33_without_32'], [False, False, True, False])


if __name__ == '__main__':
    unittest.main()
