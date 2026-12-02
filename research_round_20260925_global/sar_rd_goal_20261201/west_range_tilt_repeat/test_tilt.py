"""Check sign coherence on two halves and dual polarizations."""
import unittest

import numpy as np

from tilt_model import repeat_products


class TiltInteraction(unittest.TestCase):
    def test_reversed_half_reverses_both_signed_products(self):
        signal = np.array([[[.6, .2], [.5, .3]]])
        pair = repeat_products(signal)
        np.testing.assert_allclose(pair, [[.18, .14]])
        anti = signal.copy()
        anti[:, 1] *= -1
        np.testing.assert_allclose(repeat_products(anti), -pair)
        np.testing.assert_allclose(repeat_products(abs(anti)), pair)


if __name__ == "__main__":
    unittest.main()
