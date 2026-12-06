import unittest

import numpy as np

from study import eligible_window, threshold_counts


class PublishedWindowTest(unittest.TestCase):
    def test_both_center_shifts_must_have_128_pulses(self):
        values = np.ones((140, 40), dtype=np.complex64)
        self.assertTrue(eligible_window(values, 65, 20, 1, 140))
        self.assertFalse(eligible_window(values, 65, 20, 1, 128))
        values[129, :] = 0
        self.assertFalse(eligible_window(values, 65, 20, 1, 140))

    def test_threshold_is_inclusive_and_counts_known_roles(self):
        result = threshold_counts(np.array([1, 1, 0, 0]), np.array([1.0, 0.5, 1.0, 0.0]), 1.0)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 1))
        self.assertEqual((result["precision"], result["recall"]), (0.5, 0.5))


if __name__ == "__main__":
    unittest.main()
