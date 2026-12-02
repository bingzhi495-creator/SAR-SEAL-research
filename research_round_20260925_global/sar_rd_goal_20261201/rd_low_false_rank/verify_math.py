"""Independently verify strict score bounds and the shared ranking losses."""

from itertools import combinations, product
import unittest

import numpy as np
import torch

from margin import upper_at, width_boundary
from train import data_loss


class MarginTest(unittest.TestCase):
    def test_identical_lower_bound_is_rejected_and_duplicated_ship_counted_once(self):
        scene = dict(scores=np.array([4., 3., 2.5, 2.25, 2.]),
                     links=[[], [], [0], [0], [1]], sites=2)
        grouped = {"a": scene}
        self.assertEqual(upper_at(grouped, 3., 1.)["total"], 1)
        self.assertEqual(upper_at(grouped, 3., 1.125)["total"], 2)
        self.assertEqual(width_boundary(grouped, 3., 2)["strict_width_boundary"], 1.)

    def test_against_brute_force_on_tiny_graph(self):
        a = dict(scores=np.array([5., 2.5, 2., 1.75]),
                 links=[[], [0, 1], [0], [1]], sites=2)
        b = dict(scores=np.array([3., 1.5]),
                 links=[[], [0]], sites=1)
        grouped = {"a": a, "b": b}
        report = width_boundary(grouped, 3., 3)
        self.assertEqual(report["strict_width_boundary"], 1.5)
        for w in (0., .25, .5, .75, 1., 1.5, 2.):
            total = 0
            for scene in grouped.values():
                links = [j for score, j in zip(scene["scores"], scene["links"])
                         if score + w > 3. and j]
                feasible = [len(set(choice)) for n in range(len(links)+1)
                            for keep in combinations(links, n) for choice in product(*keep)
                            if len(set(choice)) == n]
                total += max(feasible)
            self.assertEqual(upper_at(grouped, 3., w)["total"], total)


class LossTest(unittest.TestCase):
    def test_pairwise_and_tail_match_direct_scalar_pairs(self):
        s = torch.tensor([.25, .75, -.5, 2., 0., 1.], dtype=torch.float64, requires_grad=True)
        label = torch.tensor([1, 1, 0, 0, 2, 2])
        w = torch.tensor([.2, .2, .2, .2, .1, .1], dtype=torch.float64)
        for arm, anchors, weak in (("all_pairs", [-.5, 2.], [0., 1.]),
                                   ("hard_tail", [2.], [1.])):
            terms = [np.mean([np.logaddexp(0., n - p) for n in ns for p in [.25, .75]])
                     for ns in [anchors, weak]]
            value = data_loss(s, label, w, arm)
            self.assertAlmostEqual(float(value.detach()), (2 * terms[0] + terms[1]) / 3)
            self.assertTrue(torch.isfinite(torch.autograd.grad(value, s)[0]).all())
        direct = np.logaddexp(0., s.detach().numpy()) - s.detach().numpy() * (label.numpy() == 1)
        self.assertAlmostEqual(float(data_loss(s, label, w, "pointwise").detach()), direct @ w.numpy())


if __name__ == "__main__":
    unittest.main(verbosity=2)
