import unittest

import numpy as np

from study import measure


class GuardExchangeCheck(unittest.TestCase):
    def test_true_guard_anomaly_influences_short_target_line(self):
        rng = np.random.default_rng(1)
        x = (rng.normal(size=(20, 64, 17)) + 1j * rng.normal(size=(20, 64, 17))) * .1
        time = np.arange(64)
        carrier = np.exp(2j * np.pi * 7 * time / 64)
        x[:, :, [7, 9]] += carrier[None, :, None]
        x[:, :16, 8] += (3. * carrier[:16])[None, :]
        x[:, :16, :5] *= 2
        x[:, :16, 12:] *= 2
        y = measure(x)
        self.assertGreater(np.median(y[:, 0]), np.median(y[:, 1]) + 4.)
        np.testing.assert_allclose(measure(x * (2. + 1j)), y, atol=1e-11)

    def test_empty_center_uses_guarded_fallback(self):
        x = np.ones((1, 64, 17), complex)
        x[:, :, 8] = 0.
        self.assertTrue(np.isnan(measure(x)[0]).all())


if __name__ == '__main__':
    unittest.main()
