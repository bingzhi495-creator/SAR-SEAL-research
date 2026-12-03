"""Check native support and attainable associations without opening scene data."""
import unittest
from types import SimpleNamespace

import numpy as np

from coverage import capacity, complete_views


class Rules(unittest.TestCase):
    def test_one_invalid_sample_fails_complete_aperture(self):
        class Geometry:
            def valid(self, time, col):
                return (time != 9) | (col != 15)

        center = np.array([64, 100, 100, 180])
        column = np.array([20, 20, 10, 20])
        np.testing.assert_array_equal(
            complete_views(Geometry(), 220, center, column),
            [False, True, False, False],
        )

    def test_capacity_uses_unique_associations(self):
        graph = SimpleNamespace(order={(0, 1):0, (0, 2):1, (0, 3):2},
                                neighbors=[([0, 1], "unmatched"), ([0], "unmatched"), ([0], "unmatched")],
                                events=[None,None])
        calls = np.array([[4,0,1], [3,0,2], [2,0,3]])
        self.assertEqual(capacity(graph, calls, np.array([True,True,True])), 2)
        self.assertEqual(capacity(graph, calls, np.array([False,True,True])), 1)
        self.assertEqual(capacity(graph, calls, np.array([False,False,False])), 0)


if __name__ == "__main__":
    unittest.main()

