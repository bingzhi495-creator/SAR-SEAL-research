"""Small-batch ranking surrogates with matched positive selection counts."""
import torch
from torch.nn import functional as F


def positive_indices(positive, strategy, random):
    if strategy == "all":
        return torch.arange(len(positive), device=positive.device)
    if strategy == "random":
        return random
    order = torch.argsort(positive, stable=True)
    if strategy == "lowest":
        return order[:4]
    if strategy == "boundary":
        return order[2:6]
    raise ValueError(f"Unknown positive selection {strategy}")


def ranking_loss(scores, strategy, random):
    positive, negative = scores.split(16)
    left = positive[positive_indices(positive, strategy, random)]
    ordered = torch.argsort(negative, descending=True, stable=True)
    right = negative[ordered[:2]]
    return F.softplus(right[None, :] - left[:, None]).mean()
