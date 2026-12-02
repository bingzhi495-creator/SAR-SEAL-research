"""Same physical samples must give identical Fourier values on shared bins."""

import unittest

import numpy as np

from spectrum import power_grid


class SpectrumTest(unittest.TestCase):
    def test_zero_padding_preserves_shared_power_and_normalization(self):
        n = 64
        t = .002 * np.arange(n)
        signal = np.exp(2j * np.pi * 42.75 * t)[:, None]
        a, ha = power_grid(signal, t, 64, nominal_pri=.002)
        b, hb = power_grid(signal, t, 256, nominal_pri=.002)
        np.testing.assert_array_equal(ha, hb[::4])
        np.testing.assert_allclose(a, b[::4], atol=1e-12)
        self.assertAlmostEqual(float(hb[1] - hb[0]), float(ha[1] - ha[0]) / 4)

    def test_nonuniform_times_use_actual_clock(self):
        t = 1e-3 * np.arange(64) + 2e-7 * np.sin(np.arange(64))
        z = np.exp(2j * np.pi * 55. * t)[:, None]
        a, h = power_grid(z, t, 128, nominal_pri=.001)
        f = h[77]
        expected = abs(np.sum(np.hanning(64) * z[:, 0] * np.exp(-2j * np.pi * f * t)))**2 / 64
        self.assertAlmostEqual(float(a[77, 0]), expected, places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
