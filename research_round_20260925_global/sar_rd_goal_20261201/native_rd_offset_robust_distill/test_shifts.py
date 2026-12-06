"""Verify that the shared sampler only selects physically admitted cells."""
import unittest

import numpy as np

from study import SHIFTS, shared_shifts


class ShiftAdmissionTest(unittest.TestCase):
    def test_labels_and_support_are_preserved(self):
        ready = np.array([[1, 0, 0, 0, 0], [1, 1, 0, 0, 0],
                          [1, 1, 1, 1, 1]], dtype=bool)
        rows = np.tile([0, 1, 2], (4000, 1))
        picked = shared_shifts(ready, rows, 11)
        np.testing.assert_array_equal(picked, shared_shifts(ready, rows, 11))
        self.assertTrue(ready[rows, picked].all())
        self.assertFalse(np.any(picked[:, 0]))
        self.assertTrue(0.46 < np.mean(picked[:, 1] == 0) < 0.54)
        self.assertTrue(0.46 < np.mean(picked[:, 2] == 0) < 0.54)
        self.assertEqual(set(np.unique(picked[:, 2])), set(range(len(SHIFTS))))
        self.assertFalse(np.array_equal(picked, shared_shifts(ready, rows, 29)))


if __name__ == "__main__":
    unittest.main()
