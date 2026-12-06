"""Check residual sign, support separation, and nuisance-frequency fit."""
import unittest

import numpy as np

from study import ANCHOR, BLOCKS, leave_out, peak


class ResidualResolution(unittest.TestCase):
    def test_disjoint_support(self):
        t = np.concatenate((ANCHOR, *BLOCKS))
        self.assertEqual(len(set(t)), len(t))
        self.assertEqual(len(t), 1408)

    def test_positive_and_negative_off_bin(self):
        step = .000593184
        dt = step * np.arange(336)
        for residual in (-12.34, 3.57, 77.):
            amplitude = (5 + 3j) * np.exp(2j * np.pi * residual * dt)
            f, fraction, at_edge = peak(amplitude, step)
            self.assertAlmostEqual(residual, f, places=4)
            self.assertAlmostEqual(1, fraction, places=8)
            self.assertFalse(at_edge)

    def test_independent_offset_fits(self):
        trajectory = np.array([-.5, -.2, .2, .5])
        self.assertAlmostEqual(0., leave_out(trajectory + 4., trajectory))
        self.assertGreater(leave_out(trajectory + 4., np.zeros(4)), .4)


if __name__ == "__main__":
    unittest.main()

