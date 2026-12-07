import unittest

import torch

from loss import positive_indices, ranking_loss


class RecallBoundaryTests(unittest.TestCase):
    def test_it_uses_middle_of_the_lower_tail_and_two_hard_negatives(self):
        positive = torch.tensor([4., 12., 7., 0., 15., 1., 8., 3., 11., 6., 14., 2., 10., 5., 13., 9.])
        negative = torch.arange(16, dtype=torch.float32).flip(0)
        chosen = positive_indices(positive, "boundary", torch.tensor([0, 5, 10, 15]))
        self.assertEqual(positive[chosen].tolist(), [2., 3., 4., 5.])
        all_scores = torch.cat((positive, negative)).requires_grad_()
        loss = ranking_loss(all_scores, "boundary", torch.tensor([0, 5, 10, 15]))
        loss.backward()
        indices = torch.nonzero(all_scores.grad).flatten().tolist()
        self.assertEqual(indices, sorted([0, 7, 11, 13, 16, 17]))

    def test_equal_scores_keep_the_batch_order_and_random_has_equal_count(self):
        tied = torch.ones(16)
        random = torch.tensor([0, 5, 10, 15])
        self.assertEqual(positive_indices(tied, "boundary", random).tolist(), [2, 3, 4, 5])
        self.assertEqual(positive_indices(tied, "random", random).tolist(), random.tolist())
        self.assertEqual(positive_indices(tied, "lowest", random).tolist(), [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
