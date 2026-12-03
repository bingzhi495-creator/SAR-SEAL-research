"""Validate causal geometry without reading research observations."""
import unittest

import numpy as np

from revisit_geometry import unique_lookup


class RevisitGeometryTests(unittest.TestCase):
    def test_one_to_many_ambiguity_protects_all_competing_proposals(self):
        current = np.array([[0, 0], [20, 0], [160, 0], [350, 0]])
        history = np.array([[0, 0], [174, 0], [400, 0]])
        np.testing.assert_array_equal(unique_lookup(current, history, 50), [-1, -1, 1, 2])


if __name__ == "__main__":
    unittest.main()
