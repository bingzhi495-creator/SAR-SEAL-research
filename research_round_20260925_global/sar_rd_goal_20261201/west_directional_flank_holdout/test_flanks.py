"""Check range-side sensitivity and amplitude control at a fixed spectrum."""
import unittest

import numpy as np

from directional_flanks import scores


class FlanksTest(unittest.TestCase):
    def wave(self):
        rng = np.random.default_rng(22)
        bank = rng.normal(size=(128, 6)) + 1j * rng.normal(size=(128, 6))
        t = np.arange(128)
        a = np.exp(2j * np.pi * t * 16 / 128) + .001 * bank[:, 0]
        b = np.exp(2j * np.pi * t * 48 / 128) + .001 * bank[:, 1]
        x = np.empty((128, 33), dtype=complex)
        x[:, :16] = a[:, None]
        x[:, 15:18] = (a + b)[:, None]
        x[:, 18:] = b[:, None]
        return x[None]

    def test_matched_side_exceeds_crossed_and_is_reflection_invariant(self):
        x = self.wave()
        s = scores(x)
        self.assertGreater(float(s[0, 2]), float(s[0, 0]) + .60)
        np.testing.assert_allclose(s, scores(x[..., ::-1]), atol=1e-12)
        np.testing.assert_allclose(s, scores(np.concatenate((x[:, 64:], x[:, :64]), axis=1)), atol=1e-12)

    def test_imbalance_changes_only_the_explicit_power_gate(self):
        x = self.wave()
        a = scores(x)
        x[:, :, :11] *= 5
        b = scores(x)
        np.testing.assert_allclose(a[:, :4], b[:, :4], atol=1e-12)
        self.assertGreater(float(a[0, 4]), .65)
        self.assertEqual(float(b[0, 4]), 0)

    def test_empty_look_has_no_support_for_rejection(self):
        np.testing.assert_equal(scores(np.zeros((1, 8, 33))), np.zeros((1, 5)))


if __name__ == "__main__":
    unittest.main()
