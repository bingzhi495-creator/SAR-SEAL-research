import unittest

import numpy as np

from study import spectral_views


class SpectrumAffinityTest(unittest.TestCase):
    def test_only_true_alignment_distinguishes_repeatable_central_spectrum(self):
        for pulses in (32, 64):
            n = np.arange(pulses)
            carrier = np.exp(2j * np.pi * .125 * n)
            background = np.exp(-2j * np.pi * .25 * n)
            raw = np.tile(background, (5, 1)).T
            raw[:, 2] = carrier
            score = spectral_views(raw[None])[0]
            self.assertGreater(score[0], .70)
            self.assertGreater(score[0], max(score[1:]) + .40)
            same = np.tile(carrier, (5, 1)).T
            np.testing.assert_allclose(spectral_views(same[None]), 0, atol=1e-14)

    def test_column_gains_do_not_change_shape_and_missing_center_is_undefined(self):
        rng = np.random.default_rng(23)
        x = rng.normal(size=(2, 64, 5)) + 1j * rng.normal(size=(2, 64, 5))
        gain = np.array([.03j, -9, 8 + 4j, 2, -1j])
        np.testing.assert_allclose(spectral_views(x), spectral_views(x * gain), atol=1e-14)
        x[0, :, 2] = 0
        self.assertTrue(np.isnan(spectral_views(x)[0]).all())
