import unittest

import numpy as np

from study import measure


class MirrorProductCheck(unittest.TestCase):
    def test_retains_two_sides_when_phase_relationship_repeats(self):
        time = np.arange(64)
        carrier = np.exp(2j * np.pi * 12 * time / 128)
        side = np.exp(2j * np.pi * 8 * time / 128)
        windows = np.broadcast_to(carrier[None, :, None], (2, 64, 17)).copy()
        windows[:, :, 8] += carrier * (.7 * side + .7 * side.conj())
        windows[1, 32:, 8] -= 1.4 * carrier[32:] * side[32:]
        result = measure(windows)
        self.assertGreater(result[0, 0], .2)
        self.assertGreater(result[0, 0], result[0, 1] + .04)
        self.assertGreater(result[0, 0], result[1, 0] + .2)
        self.assertGreater(result[1, 2], .2)
        np.testing.assert_allclose(measure(windows * (2. + 1j)), result, atol=1e-12)
        np.testing.assert_allclose(measure(np.concatenate((windows[:, 32:], windows[:, :32]), axis=1)),
                                   result, atol=1e-12)

    def test_missing_central_reading_falls_back_in_all_arms(self):
        windows = np.ones((1, 64, 17), dtype=complex)
        windows[:, 32:, 8] = 0
        self.assertTrue(np.isnan(measure(windows)).all())


if __name__ == "__main__":
    unittest.main()
