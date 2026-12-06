"""Check sub-bin sign and invariance with deterministic complex waveforms."""
import unittest

import numpy as np

from phase import fractional_phase


class PhaseTest(unittest.TestCase):
    def test_fractional_tones_keep_direction_and_restore_phase(self):
        samples = np.arange(64)
        for bin_ in (0, 31, 63):
            for off in (-.48, .48):
                tone = np.exp(2j * np.pi * ((bin_ - 32 + off) / 64 * samples + .265))
                estimates = fractional_phase(tone, bin_)
                self.assertAlmostEqual(estimates["offset_bins"], off, delta=.025)
                self.assertGreater(estimates["physical_sign"], .99)
                self.assertLess(estimates["integer_bin"], np.sqrt(.5))
                self.assertLess(estimates["opposite_sign"], np.sqrt(.5))


if __name__ == "__main__":
    unittest.main()
