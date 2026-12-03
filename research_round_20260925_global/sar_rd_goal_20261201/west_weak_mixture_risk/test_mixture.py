"""Check the weak-risk algebra against an exactly constructed mixture."""
import unittest
import torch

from mixture import adjusted_negative_risk


class RiskTest(unittest.TestCase):
    def test_reconstructs_the_negative_risk_of_an_exact_mixture(self):
        positive = torch.tensor([4., 6.])
        unlabeled = torch.tensor([4., 6., 1., 1., 3., 3.])
        correct = adjusted_negative_risk(unlabeled, positive, 1/3)
        self.assertAlmostEqual(float(correct), 2., places=5)

    def test_zero_and_clipping_limits(self):
        observed = torch.tensor([.2, .4])
        positive = torch.tensor([4., 6.])
        self.assertAlmostEqual(float(adjusted_negative_risk(observed, positive, 0.)), .3, places=6)
        self.assertEqual(float(adjusted_negative_risk(observed, positive, .1)), 0.)


if __name__ == "__main__":
    unittest.main()
