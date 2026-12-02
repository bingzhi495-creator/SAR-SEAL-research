"""Exercise phase features under independent rotations and a shift that keeps amplitude."""

import unittest
import numpy as np

from phase_features import summaries


class PhaseControl(unittest.TestCase):
    def test_common_nonperiodic_phase_has_unit_agreement(self):
        rng = np.random.default_rng(91)
        phase = rng.uniform(-np.pi, np.pi, size=64)
        a = (1 + rng.random(64)) * np.exp(1j * phase)
        b = (1 + rng.random(64)) * np.exp(1j * (phase + .3))
        first = summaries(a[None, :], b[None, :])
        np.testing.assert_allclose(first[0, 1], 1, rtol=0, atol=1e-12)
        self.assertLess(first[0, 2, 0], .4)
        rotated = summaries(a[None, :] * (2j), b[None, :] * (-3))
        np.testing.assert_allclose(first[0, 1:], rotated[0, 1:], rtol=0, atol=1e-12)

    def test_zeros_are_finite(self):
        s = summaries(np.zeros((1,64), "c16"), np.zeros((1,64), "c16"))
        np.testing.assert_array_equal(s, np.zeros((1,3,4)))


if __name__ == "__main__":
    unittest.main()

