"""Deterministic checks for the common-support signed line features."""
import unittest

import numpy as np

from wake_features import BRANCHES, DIRECTIONS, FIELDS, sampling, strip


class StripTest(unittest.TestCase):
    def setUp(self):
        self.offsets, self.lookup = sampling(np.array([[0., 0.]]))
        self.water = np.zeros((1, len(self.offsets)))

    def test_flat_water_has_no_line_evidence(self):
        result = strip(self.water, self.water, self.lookup)
        self.assertTrue(result["wake_ready"][0])
        for branch in BRANCHES:
            for field in FIELDS:
                self.assertEqual(result[f"{branch}_{field}"][0], 0.)

    def test_true_center_beats_equal_parallel_displacements(self):
        ideal = self.water.copy()
        x, y = self.offsets.T
        ideal[:, (x == 0.) & (y >= 120.) & (y <= 400.)] = -6.
        result = strip(ideal, ideal, self.lookup)
        self.assertEqual(result["anchored_dark_vv"][0], 6.)
        self.assertEqual(result["anchored_dark_joint"][0], 6.)
        self.assertLess(result["east_dark_joint"][0], 6.)
        self.assertLess(result["west_dark_joint"][0], 6.)
        separately = strip(ideal, self.water, self.lookup)
        self.assertEqual(separately["anchored_dark_joint"][0], 0.)

    def test_uniform_gain_does_not_change_signed_difference(self):
        rng = np.random.default_rng(329)
        a, b = (rng.normal(size=self.water.shape) for k in range(2))
        expected = strip(a, b, self.lookup)
        altered = strip(a + 20., b - 6., self.lookup)
        self.assertGreater(expected["anchored_dark_vv"][0], 0.)
        for key in expected:
            np.testing.assert_allclose(expected[key], altered[key], rtol=0., atol=1e-14)

    def test_missing_shared_sites_mask_all_branches(self):
        bad = self.water.copy()
        bad[:, np.unique(self.lookup[2, :, :2, 0])] = np.nan
        result = strip(self.water, bad, self.lookup)
        self.assertFalse(result["wake_ready"][0])
        self.assertTrue(all(np.isnan(result[f"{b}_{f}"][0]) for b in BRANCHES for f in FIELDS))

    def test_origin_and_opposites_align(self):
        self.assertEqual(self.lookup.shape[:2], (3, DIRECTIONS))
        a = self.offsets[self.lookup[0]]
        negative = a[np.roll(np.arange(DIRECTIONS), DIRECTIONS // 2)]
        np.testing.assert_array_equal(a, -negative)


if __name__ == "__main__":
    unittest.main()
