"""Exercise observation policies including measured zero and absent history."""

import unittest

import numpy as np

from temporal import fuse, historical_dates


class TemporalTest(unittest.TestCase):
    def test_missing_history_is_distinct_from_measured_zero(self):
        # Each spatial branch uses a separate history score but the same coverage.
        support = np.array([[1, 1, 0, 0, 0], [1, 0, 1, 0, 0], [0, 1, 0, 1, 0]], bool)
        delta = np.array([[[.8, .8, 0., 0., 0.]],
                          [[.3, 0., .6, 0., 0.]],
                          [[0., 0., 0., .4, 0.]]])
        result = fuse(delta, support)
        np.testing.assert_array_equal(result["recent"], [[.3, 0., .6, .4, 0.]])
        np.testing.assert_array_equal(result["strongest"], [[.8, .8, .6, .4, 0.]])
        np.testing.assert_array_equal(result["repeated"], [[.3, 0., 0., 0., 0.]])
        np.testing.assert_array_equal(result["guarded"], [[.3, 0., .6, .4, 0.]])

    def test_only_past_dates_are_selected(self):
        dates = ("20200719", "20200724", "20200824", "20200910")
        self.assertEqual(historical_dates("20200824", dates), dates[:2])
        self.assertEqual(historical_dates("20200910", dates), dates[:3])


if __name__ == "__main__":
    unittest.main(verbosity=2)
