import unittest

import numpy as np

from taper_profile import features


class WindowProfileTest(unittest.TestCase):
    def test_isolated_tone_and_independent_block_phase(self):
        t = np.arange(128)
        tone = np.exp(2j * np.pi * 37 * t / 512)
        measured = features(tone[None, :])
        self.assertAlmostEqual(measured[0, 2], 0., places=15)
        self.assertGreater(measured[0, 2], measured[0, 1])
        tone[64:] *= .2j
        np.testing.assert_allclose(features(tone[None, :]), measured, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
