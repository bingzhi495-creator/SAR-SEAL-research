"""Regress the eligible-pair boundary and gradients of bounded residual ranking."""

import unittest

import torch

from objective import loss_components


class ReversiblePairsTest(unittest.TestCase):
    def test_uses_only_pairs_whose_relative_order_can_change(self):
        inherited = torch.tensor([0.0, 0.5, 2.0, -3.0])
        final = inherited.clone().requires_grad_()
        labels = torch.tensor([True, False, False, False])
        loss, all_count, compatible_count = loss_components(final, inherited, labels, reversible=True)
        loss.backward()
        self.assertEqual((all_count, compatible_count), (3, 1))
        self.assertLess(final.grad[0].item(), 0)
        self.assertGreater(final.grad[1].item(), 0)
        self.assertEqual(final.grad[2:].tolist(), [0.0, 0.0])

    def test_no_pairs_preserves_finite_regularization(self):
        inherited = torch.tensor([0.0, 3.0])
        final = torch.tensor([0.5, 3.5], requires_grad=True)
        loss, count, compatible_count = loss_components(final, inherited, torch.tensor([True, False]), reversible=True)
        loss.backward()
        self.assertEqual((count, compatible_count), (1, 0))
        self.assertAlmostEqual(loss.item(), 0.03125)
        torch.testing.assert_close(final.grad, torch.tensor([0.0625, 0.0625]))

    def test_equal_score_control_and_candidate_have_the_same_gradient(self):
        inherited = torch.tensor([0.0, 0.0, 0.0, 0.0])
        labels = torch.tensor([True, True, False, False])
        gradients = []
        for reversible in (False, True):
            final = inherited.clone().requires_grad_()
            loss, count, compatible_count = loss_components(final, inherited, labels, reversible=reversible)
            loss.backward()
            self.assertEqual((count, compatible_count), (4, 4))
            gradients.append(final.grad)
        torch.testing.assert_close(*gradients)


if __name__ == "__main__":
    unittest.main()
