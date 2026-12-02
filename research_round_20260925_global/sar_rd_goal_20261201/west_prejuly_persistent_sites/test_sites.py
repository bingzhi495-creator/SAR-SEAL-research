"""Analytic checks of site selection, independent histories and current gating."""
import unittest

import numpy as np

from extract_sites import sampling_offsets
from site_features import NAMES, measure_site


class PersistentSiteTest(unittest.TestCase):
    def setUp(self):
        self.offsets = sampling_offsets()
        self.views = np.zeros((5, 1, len(self.offsets)), dtype=np.float32)
        self.true = np.flatnonzero((self.offsets == [100., 0.]).all(axis=1))[0]
        self.away = np.flatnonzero((self.offsets == [-100., 0.]).all(axis=1))[0]
        self.center = np.flatnonzero((self.offsets == [0., 0.]).all(axis=1))[0]

    def compute(self):
        return measure_site(self.views, self.offsets)

    def test_four_real_visits_have_recurrent_site(self):
        self.views[:, 0, self.true] = 16.
        signals = self.compute()
        self.assertTrue(signals["ready"][0])
        self.assertEqual(signals["two_history"][0], 1.)
        self.assertEqual(signals["four_history"][0], 1.)
        self.assertEqual(signals["rotated_history"][0], 0.)

    def test_holdout_visits_cannot_reselect_the_site(self):
        self.views[:2, 0, self.true] = 16.
        self.views[2:4, 0, self.away] = 24.
        self.views[4, 0, self.true] = 16.
        signals = self.compute()
        self.assertEqual(signals["two_history"][0], 1.)
        self.assertEqual(signals["four_history"][0], 0.)

    def test_separate_current_peak_protects_candidate(self):
        self.views[:4, 0, self.true] = 16.
        self.views[4, 0, self.away] = 16.
        signals = self.compute()
        self.assertEqual(signals["raw_repeat_db"][0], 16.)
        self.assertEqual(signals["raw_current_gate"][0], 0.)
        self.assertTrue(all(signals[n][0] == 0. for n in NAMES))

    def test_own_background_gain_does_not_change_feature(self):
        self.views[:, 0, self.true] = 14.
        before = self.compute()
        self.views += np.arange(5)[:, None, None] * 10.
        after = self.compute()
        for name in before:
            np.testing.assert_array_equal(before[name], after[name])

    def test_invalid_center_masks_all_history_variants(self):
        self.views[2, 0, self.center] = np.nan
        result = self.compute()
        self.assertFalse(result["ready"][0])
        self.assertTrue(all(np.isnan(result[name][0]) for name in NAMES))


if __name__ == "__main__":
    unittest.main()
