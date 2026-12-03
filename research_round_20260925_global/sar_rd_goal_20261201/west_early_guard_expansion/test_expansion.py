import unittest

import numpy as np

from expansion import batches, shuffle_auxiliary


class ExpansionTests(unittest.TestCase):
    def test_balancing_keeps_each_class_half_july_in_every_batch(self):
        days = np.repeat(["may_a", "may_b", "july_a", "july_b"], [18, 10, 20, 12])
        y = np.arange(len(days)) % 2 == 0
        auxiliary = np.char.startswith(days, "may")
        draw = batches(y, days, auxiliary, seed=11, policy="source_balanced", steps=24)
        np.testing.assert_array_equal(y[draw].sum(axis=1), np.full(24, 12))
        for label in (False, True):
            count = ((y[draw] == label) & auxiliary[draw]).sum(axis=1)
            np.testing.assert_array_equal(count, np.full(24, 6))
        np.testing.assert_array_equal(draw, batches(y, days, auxiliary, seed=11, policy="source_balanced", steps=24))

    def test_auxiliary_control_moves_only_guard_tuples_within_score_band(self):
        days = np.repeat(["may_a", "may_b", "july_a"], 12)
        auxiliary = np.char.startswith(days, "may")
        value = np.arange(len(days), dtype=float)
        x = np.column_stack((value, value**2, -value, 3 * value))
        out = shuffle_auxiliary(x, days, auxiliary, seed=11)
        np.testing.assert_array_equal(out[:, 0], x[:, 0])
        np.testing.assert_array_equal(out[~auxiliary], x[~auxiliary])
        self.assertTrue(np.any(out[auxiliary, 1:] != x[auxiliary, 1:]))
        for k in range(4):
            window = slice(6*k, 6*(k+1))
            np.testing.assert_array_equal(np.sort(out[window, 1:], axis=0), np.sort(x[window, 1:], axis=0))
