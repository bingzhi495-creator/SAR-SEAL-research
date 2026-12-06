"""Check that strict and parent support actually use different sample masks."""
import unittest

import numpy as np

from study import measured


class Geometry:
    def valid(self, pulse, distance):
        return (pulse >= 4) & (distance >= 0)


class SupportTests(unittest.TestCase):
    def test_parent_can_accept_samples_outside_the_focused_chip(self):
        raw = np.ones((20, 12), dtype=complex)
        row = np.array([0, 12, 20])
        col = np.array([5, 5, 5])
        pulse = np.array([4, 12, 18])
        parent = lambda _, t, x: (t >= 0) & (x >= 0)
        args = (raw, Geometry(), parent, row, col, pulse, col)
        self.assertEqual(measured(*args, (8, 9, 0, True)).tolist(), [1])
        self.assertEqual(measured(*args, (8, 9, 0, False)).tolist(), [0, 1])
        self.assertEqual(measured(*args, (8, 9, -1, False)).tolist(), [1])

    def test_zero_track_and_nonfinite_sample_fail_even_under_parent_mask(self):
        raw = np.ones((20, 12), dtype=complex)
        raw[:, 1] = 0
        raw[9, 7] = np.nan
        row, col, pulse = np.array([6, 9]), np.array([3, 7]), np.array([6, 9])
        parent = lambda _, t, x: (t >= 0) & (x >= 0)
        args = (raw, Geometry(), parent, row, col, pulse, col)
        self.assertEqual(measured(*args, (8, 7, 0, False)).tolist(), [])
        self.assertEqual(measured(*args, (8, 1, 0, False)).tolist(), [0])


if __name__ == "__main__":
    unittest.main()
