import unittest

import numpy as np

from study import feature_sets, phase_contrast


class PhaseTests(unittest.TestCase):
    def test_separable_phase_cancels_in_closure(self):
        rng = np.random.default_rng(72)
        x = rng.normal(size=(8, 9)) + 1j*rng.normal(size=(8, 9))
        factors = np.exp(1j*(rng.normal(size=(8, 1)) + rng.normal(size=(1, 9))))
        self.assertAlmostEqual(phase_contrast(x), phase_contrast(x*factors), places=12)

    def test_controls_have_identical_power_features(self):
        rng = np.random.default_rng(91)
        x = rng.normal(size=(8, 9)) + 1j*rng.normal(size=(8, 9))
        result = feature_sets(x)
        np.testing.assert_array_equal(result["brightness"][:2], result["zero"][:2])
        np.testing.assert_array_equal(result["brightness"][:2], result["average"][:2])
        self.assertNotAlmostEqual(result["zero"][2], result["average"][2])
        self.assertIsNone(feature_sets(np.eye(8, 9, dtype=complex)))


if __name__ == "__main__":
    unittest.main()
