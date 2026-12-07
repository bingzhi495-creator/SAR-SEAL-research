import unittest

import numpy as np
import torch

from joint import JointHead, marginal_product, local_destroy, power_map


class SameMarginals(unittest.TestCase):
    def test_positive_nonseparable_power_keeps_every_linear_marginal(self):
        rng = np.random.default_rng(23)
        power = rng.lognormal(size=(16, 33))
        power /= power.sum()
        for control in (marginal_product(power), local_destroy(power)):
            self.assertFalse(np.allclose(control, power))
            self.assertTrue((control >= 0).all())
            np.testing.assert_allclose(control.sum(axis=0), power.sum(axis=0), atol=1e-14)
            np.testing.assert_allclose(control.sum(axis=1), power.sum(axis=1), atol=1e-14)
        self.assertGreater(np.linalg.matrix_rank(local_destroy(power)), 1)
        self.assertEqual(np.linalg.matrix_rank(marginal_product(power)), 1)

    def test_zero_energy_fallback_is_finite_and_conserves_mass(self):
        p = power_map(np.zeros((128, 33), dtype=np.complex64))
        self.assertAlmostEqual(p.sum(), 1)
        self.assertTrue(np.isfinite(p).all())
        np.testing.assert_allclose(local_destroy(p), p)

    def test_joint_output_starts_exactly_zero(self):
        model = JointHead()
        self.assertEqual(model(torch.ones((1, 1, 16, 33))).item(), 0)


if __name__ == "__main__":
    unittest.main()
