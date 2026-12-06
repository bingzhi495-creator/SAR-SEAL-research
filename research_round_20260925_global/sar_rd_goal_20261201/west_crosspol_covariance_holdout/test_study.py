import unittest

import numpy as np

from study import measure


class CrossPolCovarianceCheck(unittest.TestCase):
    def test_actual_background_correlation_separates_opposite_target(self):
        rng = np.random.default_rng(14)
        a = rng.normal(size=(2, 64, 17)) + 1j * rng.normal(size=(2, 64, 17))
        perturb = .04 * (rng.normal(size=a.shape) + 1j * rng.normal(size=a.shape))
        b = a + perturb
        b[..., 7:10] *= -1
        combined = np.stack((a, b), axis=-1)
        z = measure(combined)
        self.assertTrue(np.all(z[:, 0] > z[:, 1] + 5.))
        self.assertTrue(np.all(z[:, 0] > z[:, 2] + 5.))
        self.assertTrue(np.all(z[:, 0] > z[:, 3] + 5.))

    def test_independent_constant_complex_gains_do_not_change_scores(self):
        rng = np.random.default_rng(23)
        a = rng.normal(size=(2, 64, 17, 2)) + 1j * rng.normal(size=(2, 64, 17, 2))
        np.testing.assert_allclose(measure(a * np.array([1 + 2j, 3 - 2j])), measure(a), atol=1e-10)
        a[0, :, :, 1] = 0
        self.assertTrue(np.isnan(measure(a)[0]).all())


if __name__ == '__main__':
    unittest.main()
