"""Pairwise logistic loss for bounded correction of an inherited RD ordering."""

import torch
from torch.nn import functional as F


RESIDUAL_HALF_WIDTH = 1.0
TEMPERATURE = 0.25
RESIDUAL_PENALTY = 0.125


def loss_components(final, inherited, is_ship, *, reversible):
    ship = is_ship.bool()
    if not ship.any() or ship.all():
        raise ValueError("Each ranking batch must include both known identities")
    inherited_gap = inherited[~ship, None] - inherited[None, ship]
    eligibility = inherited_gap.abs() < 2 * RESIDUAL_HALF_WIDTH
    final_gap = final[~ship, None] - final[None, ship]
    pair_losses = F.softplus(final_gap / TEMPERATURE)
    if reversible:
        loss = (pair_losses * eligibility).sum() / eligibility.sum().clamp_min(1)
    else:
        loss = pair_losses.mean()
    residual = final - inherited
    return loss + RESIDUAL_PENALTY * residual.square().mean(), eligibility.numel(), int(eligibility.sum())


class PairObjective:
    def __init__(self, reversible):
        self.reversible = reversible
        self.batches = 0
        self.pair_slots = 0
        self.reversible_slots = 0
        self.batches_without_reversible_pairs = 0

    def __call__(self, final, inherited, is_ship):
        loss, pair_slots, reversible_slots = loss_components(final, inherited, is_ship, reversible=self.reversible)
        self.batches += 1
        self.pair_slots += pair_slots
        self.reversible_slots += reversible_slots
        self.batches_without_reversible_pairs += int(reversible_slots == 0)
        return loss

    def receipt(self):
        return dict(batches=self.batches, all_pair_slots=self.pair_slots,
                    reversible_pair_slots=self.reversible_slots,
                    chosen_pair_slots=self.reversible_slots if self.reversible else self.pair_slots,
                    batches_without_reversible_pairs=self.batches_without_reversible_pairs,
                    bound=RESIDUAL_HALF_WIDTH, temperature=TEMPERATURE, residual_penalty=RESIDUAL_PENALTY)
