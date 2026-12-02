"""Check the tail and across-acquisition risk with small adversarial examples."""
import unittest

import torch

from tail import tail_loss, centered_scene_risk


class Risk(unittest.TestCase):
    def test_only_operating_band_and_hardest_negatives_contribute(self):
        scores = torch.arange(50, dtype=torch.float64)
        roles = torch.tensor([2] * 10 + [1] * 20 + [0] * 20)
        scores.requires_grad_()
        tail_loss(scores, roles).backward()
        indices = torch.nonzero(scores.grad != 0, as_tuple=True)[0].tolist()
        self.assertEqual(indices, [1, 2, 26, 27, 28, 29, 46, 47, 48, 49])

    def test_equal_excess_is_unchanged_and_worst_day_raises_risk(self):
        self.assertAlmostEqual(float(centered_scene_risk(torch.tensor([1., 1., 1.]))), 1., places=6)
        observed = float(centered_scene_risk(torch.tensor([-1., 0., 1.])))
        self.assertGreater(observed, 0.)
        self.assertLess(observed, 1.)


if __name__ == "__main__":
    unittest.main()
