import unittest

import numpy as np

from study import shape_scores


class MatchedSpectrum(unittest.TestCase):
    def test_two_lines_and_wrong_frequency(self):
        t = np.arange(128)
        wave = (np.exp(2j * np.pi * 12 * t / 128) + .7 * np.exp(2j * np.pi * 30 * t / 128))
        spectrum = wave[None, :, None] * np.ones((1, 1, 33))
        original = shape_scores(spectrum)[0]
        self.assertGreater(original[2], .999)
        self.assertGreater(original[2], original[0] + .90)
        bad = spectrum.copy()
        bad[:, :, 15:18] *= np.exp(2j * np.pi * 32 * t / 128)[None, :, None]
        self.assertLess(shape_scores(bad)[0, 2], .1)

    def test_gain_and_swap(self):
        rng = np.random.default_rng(17)
        samples = rng.normal(size=(4, 64, 33)) + 1j * rng.normal(size=(4, 64, 33))
        expected = shape_scores(samples)
        np.testing.assert_allclose(shape_scores(samples * (2.0 - 0.7j)), expected, atol=1e-12)
        np.testing.assert_allclose(shape_scores(np.roll(samples, 32, axis=1)), expected, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
