"""Synthetic controls for the RD power-distribution measurement."""
import unittest

import numpy as np

from shape import randomized_blocks, information


class ShapeControls(unittest.TestCase):
    def test_equal_marginals_after_two_pass_control(self):
        x = np.random.default_rng(20).uniform(.01, 30., (3, 16, 17))
        y = randomized_blocks(x)
        np.testing.assert_allclose(x.sum(axis=1), y.sum(axis=1))
        np.testing.assert_allclose(x.sum(axis=2), y.sum(axis=2))
        self.assertTrue(np.any(np.abs(x-y) > .1))

    def test_separable_zero_information(self):
        a = np.arange(1, 17, dtype=float)
        b = np.arange(1, 18, dtype=float)
        data = (a[:, None] * b[None, :])[None]
        self.assertLess(abs(information(data)[0]), 1e-12)

    def test_correlated_power_has_positive_information(self):
        data = np.ones((1, 16, 17))
        data[0, np.arange(16), np.arange(16)] = 20.
        self.assertGreater(information(data)[0], .2)


if __name__ == "__main__":
    unittest.main()
