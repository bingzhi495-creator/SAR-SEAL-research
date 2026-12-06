"""Check finer Doppler detection and prediction from the opposite half."""
import unittest

import numpy as np

from fine import detect, residual


class ResidualTest(unittest.TestCase):
    def test_fine_offset_is_separate_from_static_and_half_reversal(self):
        time = np.arange(128)
        tone = np.exp(2j * np.pi * time / 32)
        reverse = np.r_[tone[:64], tone[:64].conj()]
        self.assertEqual(detect(np.stack((tone, np.ones(128), reverse))).tolist(),
                         [True, False, False])

    def test_static_line_prediction_uses_only_the_other_half(self):
        station = np.ones(128, dtype=complex)
        observation = station.copy()
        observation[:64] *= 4
        actual = residual(observation, station, shift=False)
        np.testing.assert_allclose(actual[:64], 4 - 1 / 1.05)
        np.testing.assert_allclose(actual[64:], 1 - 4 / 1.05)
        np.testing.assert_allclose(residual(observation, station, shift=True), observation)
 

if __name__ == "__main__":
    unittest.main()
