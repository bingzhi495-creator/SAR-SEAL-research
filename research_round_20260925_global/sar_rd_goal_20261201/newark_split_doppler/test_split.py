"""Check the disjoint pilot/confirmation behavior on fixed analytic tones."""

import unittest

import numpy as np

from experiment import HALF, OFFSETS, split_scores


class SplitDopplerTest(unittest.TestCase):
    def test_persistent_tone_survives_a_constant_phase_change(self):
        tick = np.arange(2 * HALF, dtype=float)
        x = np.exp(2j * np.pi * (3. / HALF) * tick)
        y = x.copy()
        y[HALF:] *= np.exp(1.1j)
        first, bins = split_scores(x[None], tick)
        changed, _ = split_scores(y[None], tick)
        np.testing.assert_array_equal(OFFSETS[bins], [[3, 3]])
        np.testing.assert_allclose(changed["same_frequency"], first["same_frequency"], atol=2e-15)
        self.assertGreater(float(first["same_frequency"][0]), .5)
        self.assertLess(float(first["mirror_frequency"][0]), .001)
        self.assertLess(float(first["displaced_frequency"][0]), .001)

    def test_one_half_tone_does_not_confirm_another_tone(self):
        ticks = np.arange(2 * HALF, dtype=float)
        tone = np.exp(2j * np.pi * np.r_[3 * ticks[:HALF], -3 * ticks[HALF:]] / HALF)
        out, bins = split_scores(tone[None], ticks)
        np.testing.assert_array_equal(OFFSETS[bins], [[3, -3]])
        self.assertLess(float(out["same_frequency"][0]), .001)
        self.assertGreater(float(out["mirror_frequency"][0]), .5)


if __name__ == "__main__":
    unittest.main()

