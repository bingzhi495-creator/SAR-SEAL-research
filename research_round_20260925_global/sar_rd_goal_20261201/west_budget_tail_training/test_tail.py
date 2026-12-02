"""Check tail and recall losses on explicit, controlled ordered scores."""

import unittest

import torch

from train_tail import supervised_edges, weak_tail


class TailBudgetTest(unittest.TestCase):
    def test_eligible_exact_rank(self):
        p = torch.arange(1., 11.)
        n = torch.tensor([4., 7., 9., 11., 12., 15.])
        bottom, upper = supervised_edges(p,n)
        self.assertEqual(int(bottom),3)
        self.assertEqual(int(upper),9)

    def test_budget_count_exemption_changes_which_score_is_penalized(self):
        p = torch.linspace(50., 150., 190)
        q = p.clone()
        q[-19:] += 1000.
        self.assertAlmostEqual(float(weak_tail(p,-2.)), float(weak_tail(q,-2.)), places=6)
        q[-20] += 2000.
        self.assertGreater(float(weak_tail(q,-2.)), float(weak_tail(p,-2.)))

    def test_permuted_input_retains_edges(self):
        p, n = torch.randn(17),torch.randn(12)
        x=supervised_edges(p,n)
        y=supervised_edges(p.flip(0),n.roll(3))
        self.assertEqual(x,y)


if __name__ == "__main__":
    unittest.main()

