import unittest

import numpy as np

from study import packed_power, spectral_average


class BandwidthTest(unittest.TestCase):
    def test_centered_even_pool_and_energy(self):
        stripe = np.zeros((128,1))
        stripe[0] = 1
        scanned = spectral_average(stripe, 12)
        self.assertAlmostEqual(scanned.sum(), 1)
        self.assertAlmostEqual(scanned[6,0], 0.5/12)
        self.assertAlmostEqual(scanned[-6,0], 0.5/12)
        self.assertAlmostEqual(scanned[5,0], 1/12)
        x = np.ones((8,33),complex)
        x[:,16] *= np.exp(2j*np.pi*np.arange(8)/8)
        out = packed_power(x)
        self.assertEqual(out.shape, (128,33))
        self.assertLess(abs(out.sum()/(np.abs(x*np.hanning(8)[:,None])**2).sum()-1),1e-12)


if __name__ == "__main__":
    unittest.main()
