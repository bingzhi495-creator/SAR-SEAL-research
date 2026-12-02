"""Analytic checks on common-support covariance controls."""
import unittest

import numpy as np

from whitening import ace


class WhiteningTest(unittest.TestCase):
    def test_isotropic_covariance_matches_scalar_and_rotated_controls(self):
        x = np.array([1., 2j, 1., -1j, 4., 3j, .1, .5j])
        r = np.repeat(np.eye(8, dtype=complex), 3, axis=0)
        scores = ace(x, r)
        np.testing.assert_allclose([scores["actual"], scores["rotated"]], scores["iid"], atol=1e-12)

    def test_correlated_clutter_can_be_downweighted(self):
        s = np.ones(8) / np.sqrt(8)
        nuisance = np.r_[np.ones(4), -np.ones(4)] * (1j / np.sqrt(8))
        u = (s + nuisance) / np.sqrt(2)
        background = np.repeat(u[None], 30, axis=0)
        clutter = ace(u, background)
        target = ace(.6 * u + .5 * s, background)
        self.assertLess(clutter["actual"], clutter["iid"])
        self.assertGreater(target["actual"] - clutter["actual"], target["iid"] - clutter["iid"])
        np.testing.assert_allclose(list(target.values()), list(ace(2j * (.6*u + .5*s), 5 * background).values()),
                                   atol=1e-12)


if __name__ == "__main__":
    unittest.main()
