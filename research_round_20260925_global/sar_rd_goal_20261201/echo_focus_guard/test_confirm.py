import unittest

import numpy as np

from confirm import auc, lock_cut, numerical_contrasts, pairs


class ConfirmationTest(unittest.TestCase):
    def test_paired_power_contrast_cancels_chip_gain(self):
        examples = np.ones((2, 13, 4))
        examples[:, 2] = 4
        expected = np.full((2, 4), 10 * np.log10(4))
        np.testing.assert_allclose(numerical_contrasts(examples), expected)
        np.testing.assert_allclose(numerical_contrasts(examples * 1e9), expected)

    def test_lock_counts_and_ties(self):
        scores = np.arange(20)
        self.assertEqual(lock_cut(scores), 1)
        self.assertEqual(lock_cut(np.ones(20)), 1)
        self.assertAlmostEqual(auc(np.array([True, False]), np.array([1., 1.])), .5)

    def test_pairs_observe_beam_and_score(self):
        roles = np.array(["tp", "tp", "explicit_nonship", "explicit_nonship", "explicit_nonship"])
        use = np.ones(5, dtype=bool)
        beams = np.array([1, 2, 1, 2, 1])
        scores = np.array([2., 2.05, 2.1, 2.3, 2.01])
        got = pairs(roles, use, beams, scores)
        np.testing.assert_array_equal(got, [[0, 4]])


if __name__ == "__main__":
    unittest.main()
