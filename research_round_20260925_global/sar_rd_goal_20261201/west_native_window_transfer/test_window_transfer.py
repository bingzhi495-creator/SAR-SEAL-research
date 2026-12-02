"""Exercise the measured-only correction on naturally missing nested windows."""
import unittest

import numpy as np

from scoring import apply_penalty


class Routing(unittest.TestCase):
    def test_new_window_only_changes_requested_and_measured_rows(self):
        calls = np.array([[.8, 4, 3], [.7, 1, 2], [.6, 2, 1]])
        scores = apply_penalty(calls, np.array([False, True, False]), np.array([.2]))
        np.testing.assert_allclose(scores[:, 0], [.8, .3, .6])
        np.testing.assert_array_equal(scores[:, 1:], calls[:, 1:])
        np.testing.assert_allclose(calls[:, 0], [.8, .7, .6])


if __name__ == "__main__":
    unittest.main()
