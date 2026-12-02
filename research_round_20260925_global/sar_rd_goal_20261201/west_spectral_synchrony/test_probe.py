"""Test the synchronous spectral readout without depending on candidate data."""

import unittest
import numpy as np
from probe import BINS, scores, powers


class SynchronyTest(unittest.TestCase):
    def test_window_and_frequency_controls(self):
        tone = np.exp(2j*np.pi*BINS[[0, 1, 2, 4], None]*np.arange(64)/64)
        data = tone.reshape(1, 256)
        q = powers(data)
        result = scores(q, q)[0]
        self.assertAlmostEqual(result[0], 1., places=12)
        self.assertLess(result[1], .70)
        self.assertLess(result[2], .70)

    def test_invariance_to_independent_window_gain_and_phase(self):
        rng = np.random.default_rng(421)
        first = rng.normal(size=(8, 4, 64)) + 1j*rng.normal(size=(8, 4, 64))
        second = first + rng.normal(size=first.shape)
        gain = rng.uniform(.2, 2., size=(8, 4, 1)) * np.exp(1j*rng.uniform(-3, 3, size=(8, 4, 1)))
        a = scores(powers(first), powers(second))
        b = scores(powers(first.reshape(-1, 256)), powers((second*gain).reshape(-1, 256)))
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)


if __name__ == "__main__":
    unittest.main()

