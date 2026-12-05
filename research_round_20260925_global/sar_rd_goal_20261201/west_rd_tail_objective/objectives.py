"""Sparse low-false-alarm ranking losses for the bounded RD residual head."""

from math import ceil

import torch
from torch.nn import functional as F


RANKED_OBJECTIVES = ("all_pairs", "high_nonship", "both_tails")
QUARTILE = .25
TEMPERATURE = .25


def ranking_loss(final_scores, is_ship, objective):
    if objective not in RANKED_OBJECTIVES:
        raise ValueError(f"Unknown ranking objective {objective!r}")
    positive = final_scores[is_ship]
    negative = final_scores[~is_ship]
    if not len(positive) or not len(negative):
        raise ValueError("A ranking batch must include both known classes.")
    if objective != "all_pairs":
        negative = torch.topk(negative, ceil(QUARTILE * len(negative))).values
    if objective == "both_tails":
        positive = torch.topk(positive, ceil(QUARTILE * len(positive)), largest=False).values
    separation = negative[:, None] - positive[None, :]
    return F.softplus(separation / TEMPERATURE).mean()


def mixed_loss(final_scores, is_ship, objective):
    is_ship = is_ship.bool()
    point = F.binary_cross_entropy_with_logits(final_scores, is_ship.to(final_scores.dtype))
    if objective == "point":
        return point
    return .5 * (point + ranking_loss(final_scores, is_ship, objective))

