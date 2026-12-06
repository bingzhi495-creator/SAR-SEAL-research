"""Validate the same-bin complex line and the exact orthogonal control."""
import unittest

import numpy as np

from study import line_views


class SpectralLineTest(unittest.TestCase):
    def test_real_center_line_has_an_advantage_over_orthogonal_control(self):
        rng = np.random.default_rng(5138)
        for width in (32, 64):
            pulses = np.arange(width)
            raw = rng.normal(size=(1, width, 5)) + 1j * rng.normal(size=(1, width, 5))
            raw[0, :, 2] = 8 * np.exp(2j * np.pi * 21 * pulses / 128)
            values = line_views(raw)
            self.assertGreater(values[0, 0], values[0, 1] + 8)
            np.testing.assert_allclose(line_views(raw * (2 - 3j)), values, atol=1e-9)

    def test_same_line_in_background_is_not_isolated(self):
        t = np.arange(64)
        tone = np.exp(2j * np.pi * 21 * t / 128)
        raw = tone[None, :, None] * np.array([1., .5, 5., .5, 2.])[None, None, :]
        v = line_views(raw)[0]
        self.assertAlmostEqual(v[0], 0.0, places=9)
        self.assertGreater(v[2], 6.0)

    def test_empty_batch_and_short_windows_are_left_to_caller_support(self):
        self.assertEqual(line_views(np.empty((0, 64, 5))).shape, (0, 3))
        with self.assertRaises(ValueError):
            line_views(np.ones((1, 8, 5)))


if __name__ == "__main__":
    unittest.main()
