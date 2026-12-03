import unittest

import numpy as np

from phase_gate import retain_peak_values, wrong_site_phase


class PhaseGateTest(unittest.TestCase):
    def test_both_control_values_come_from_true_peak_winner(self):
        observed = {}
        retain_peak_values(observed, np.array([[.7, 10., 12.], [.4, 3., 8.]]),
                           np.array([5., 3.]), np.array([.2, .1]))
        retain_peak_values(observed, np.array([[.7, 10., 12.], [.6, 3., 8.]]),
                           np.array([80., 4.]), np.array([.5, .3]))
        self.assertEqual(observed[(10, 12)], (.7, 5., .2))
        self.assertEqual(observed[(3, 8)], (.6, 4., .3))

    def test_mismatch_preserves_distinct_power_group_distributions(self):
        p = np.arange(16.)[::-1]
        s = p.copy() * .1
        shifted = wrong_site_phase(p, s)
        self.assertTrue(np.all(shifted != s))
        for ids in (np.arange(8), np.arange(8, 16)):
            np.testing.assert_array_equal(np.sort(shifted[ids]), np.sort(s[ids]))


if __name__ == "__main__":
    unittest.main()
