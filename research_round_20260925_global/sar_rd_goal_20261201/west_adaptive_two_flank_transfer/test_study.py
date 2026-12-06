"""Behavior checks for true and translated two-flank spectral templates."""
import unittest

import numpy as np

from two_flank import FIT, spectrum_scores


class IndependentFlankTests(unittest.TestCase):
    def wave(self, left, center, right):
        points = np.arange(128)[:, None]
        frequencies = np.full(33, center)
        frequencies[FIT[0]] = left
        frequencies[FIT[1]] = right
        return np.exp(2j * np.pi * points * frequencies / 128)[None]

    def test_matching_both_flanks_exceeds_shifted_controls(self):
        scores = spectrum_scores(self.wave(9, 9, 9))[0]
        self.assertGreater(scores[2], .999)
        self.assertGreater(scores[2], max(scores[0], scores[4]) + .9)

    def test_single_side_support_is_not_two_side_support(self):
        x = self.wave(9, 9, 41)
        values = spectrum_scores(x)[0]
        self.assertGreater(values[1], .999)
        self.assertLess(values[2], .1)
        flipped = spectrum_scores(x[..., ::-1])[0]
        np.testing.assert_allclose(values[[1, 2, 3]], flipped[[1, 2, 3]], atol=1e-12)

    def test_blank_window_has_no_false_similarity(self):
        np.testing.assert_equal(spectrum_scores(np.zeros((1, 32, 33))), np.zeros((1, 5)))


if __name__ == "__main__":
    unittest.main()
