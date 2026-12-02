"""Tiny numerical checks of the phase-shape readout."""

import unittest
import numpy as np

from experiment import phase_curvature


class PhaseCurvatureTest(unittest.TestCase):
    def test_drift_and_magnitude_invariance_and_permutation_degradation(self):
        time = np.arange(256)
        constant_curvature = .008 * time**2
        original = np.exp(1j*constant_curvature)
        changed = np.linspace(.1,5,len(time))*np.exp(1j*(constant_curvature + 1.2 + .49*time))
        after = np.random.default_rng(3).permutation(original)
        value, _ = phase_curvature(np.stack((original,changed,after)))
        np.testing.assert_allclose(value[:2], [1.,1.], rtol=0, atol=2.e-14)
        self.assertLess(value[2], .5)


if __name__ == "__main__":
    unittest.main()

