"""Verify the ranking tails and the sign of their gradients."""

import torch
from torch.nn import functional as F
from objectives import mixed_loss, ranking_loss


logits = torch.tensor([3., 1., 0., -1., -2., 0., 2., 4.], dtype=torch.float64, requires_grad=True)
ships = torch.tensor([True, True, True, True, False, False, False, False])
poor = ranking_loss(logits, ships, "both_tails")
expected = F.softplus(torch.tensor((4. - -1.) / .25, dtype=torch.float64))
torch.testing.assert_close(poor, expected)
poor.backward()
assert torch.equal(logits.grad != 0, torch.tensor([False, False, False, True, False, False, False, True]))
assert logits.grad[3] < 0 < logits.grad[-1]
point = F.binary_cross_entropy_with_logits(logits, ships.double())
torch.testing.assert_close(mixed_loss(logits, ships, "point"), point)
order = torch.tensor([4, 0, 5, 7, 3, 6, 1, 2])
for arm in ("all_pairs", "high_nonship", "both_tails"):
    before = mixed_loss(logits, ships, arm)
    after = mixed_loss(logits[order], ships[order], arm)
    torch.testing.assert_close(before, after)
assert ranking_loss(logits, ships, "both_tails") > ranking_loss(logits, ships, "high_nonship")
assert ranking_loss(logits, ships, "high_nonship") > ranking_loss(logits, ships, "all_pairs")

