"""Compare the lower operating band of ships with each class of hardest alarms."""
import math

import torch
from torch.nn.functional import softplus


def tail_loss(scores, role):
    p = scores[role == 2].sort(stable=True).values
    n = scores[role == 1]
    w = scores[role == 0]
    assert len(p) > 0 and len(n) > 0
    lo = math.floor(.10 * len(p))
    hi = max(lo + 1, math.ceil(.30 * len(p)))
    margin_ships = p[lo:hi]
    hard = n.sort(stable=True).values[-max(4, math.ceil(.20 * len(n))):]
    miss = softplus(hard[:, None] - margin_ships + .25).mean()
    if not len(w):
        return miss
    weak = w.sort(stable=True).values[-max(4, math.ceil(.10 * len(w))):]
    drawback = softplus(weak[:, None] - margin_ships + .25).mean()
    return (miss + .25 * drawback) / 1.25


def centered_scene_risk(excess):
    temperature = .25
    smooth_max = temperature * (torch.logsumexp(excess / temperature, dim=0) - math.log(len(excess)))
    return .6 * excess.mean() + .4 * smooth_max
