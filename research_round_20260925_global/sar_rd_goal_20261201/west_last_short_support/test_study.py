import unittest
from types import SimpleNamespace

import numpy as np

from study import gaps


class SourceWindowTests(unittest.TestCase):
    def test_locked_indices_and_both_halves(self):
        geo = SimpleNamespace(first_valid=np.array([0] * 40), last_valid=np.array([1] * 40),
                              burst_row=1, first_sample=1, focused=lambda t, x: (t, x))
        raw = np.ones((20, 2), dtype=complex)
        raw[:2, 0] = 0
        bound, mask, valid = gaps(geo, raw, np.array([3, 10, 10]), np.array([0, 1, 3]), 3)
        self.assertEqual(np.min(np.flatnonzero(valid[0])), 4)
        self.assertTrue(valid[1, 3])
        self.assertFalse(bound[2].any())
        self.assertTrue(np.all(~valid | mask))


if __name__ == "__main__":
    unittest.main()
