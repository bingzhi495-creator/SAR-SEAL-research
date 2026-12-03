"""Regression checks for rank-based suppression without new reports."""
import unittest

import numpy as np

from confirm import demote, veto


class OnlyDemoteTest(unittest.TestCase):
    def test_missing_and_tied_secondary_scores_do_not_demote(self):
        original = np.arange(256, dtype=float)
        evidence = np.ones(256)
        evidence[0] = np.nan
        np.testing.assert_array_equal(veto(evidence, original, 128., True), np.zeros(256))

    def test_penalty_demotes_only_low_secondary_fraction_and_preserves_locations(self):
        original = np.arange(128, dtype=float)
        evidence = original.copy()
        evidence[0] = np.nan
        penalty = veto(evidence, original, 64., False)
        self.assertEqual(penalty[0], 0.)
        self.assertGreater(penalty[1], 0.)
        self.assertEqual(penalty[-1], 0.)
        candidates = np.column_stack([original, original + 1, original + 2])
        adjusted = demote(candidates, penalty, .5)
        self.assertTrue(np.all(adjusted[:, 0] <= candidates[:, 0]))
        np.testing.assert_array_equal(adjusted[:, 1:], candidates[:, 1:])


if __name__ == "__main__":
    unittest.main()
