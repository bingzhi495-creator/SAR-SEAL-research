import unittest

import numpy as np

from condition import fitted_stats, normalized


class ConditionalStatsTest(unittest.TestCase):
    def test_same_scene_normalization_cancels_per_bin_gain_and_scale(self):
        score = np.repeat([-3.75, -3.40], 40)
        clean = np.arange(80, dtype=float).reshape(-1, 1) % 40
        transformed = clean * np.repeat([2., 3.], 40)[:, None] + np.repeat([10., 100.], 40)[:, None]
        valid = np.ones(len(score), dtype=bool)
        a = fitted_stats(score, clean, valid)
        b = fitted_stats(score, transformed, valid)
        np.testing.assert_allclose(normalized(score, clean, a, "conditional"),
                                   normalized(score, transformed, b, "conditional"))
        self.assertGreater(np.abs(normalized(score, transformed, b, "conditional") -
                                  normalized(score, transformed, b, "wrong_bucket")).mean(), .35)

    def test_sparse_bin_uses_otherwise_unlabeled_global_reference(self):
        score = np.r_[np.full(40, -3.75), -3.40]
        x = np.arange(len(score), dtype=float).reshape(-1, 1)
        stats = fitted_stats(score, x, np.ones(len(score), dtype=bool))
        np.testing.assert_array_equal(normalized(score[-1:], x[-1:], stats, "conditional"),
                                      normalized(score[-1:], x[-1:], stats, "global"))


if __name__ == "__main__":
    unittest.main()
