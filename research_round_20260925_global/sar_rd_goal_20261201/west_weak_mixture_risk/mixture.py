"""Positive-contamination sensitivity for a weak RD negative gallery."""
import torch
from torch import nn
from torch.nn import functional as F


ASSUMPTIONS = {"known_only": None, "weak_pi0": 0., "weak_pi025": .025,
               "weak_pi10": .1, "weak_pi20": .2}
SEEDS = (11, 29, 47)
UPDATES = 160


def adjusted_negative_risk(unlabeled, positive, prior):
    return (unlabeled.mean() - prior * positive.mean()).clamp_min(0.) / (1. - prior)


def fit_head(x, y, positive_proxy, u, prior, seed):
    torch.manual_seed(seed)
    head = nn.Sequential(nn.Linear(x.shape[1], 4), nn.Tanh(), nn.Linear(4, 1))
    optimizer = torch.optim.AdamW(head.parameters(), lr=.01, weight_decay=.03)
    active = [0 for _ in u]
    final = {}
    for update in range(UPDATES):
        optimizer.zero_grad(set_to_none=True)
        f = head(x).ravel()
        positive_risk = F.softplus(-f[y]).mean()
        explicit_risk = F.softplus(f[~y]).mean()
        if prior is None:
            weak_risk = None
            loss = .5 * (positive_risk + explicit_risk)
        else:
            weak = [F.softplus(head(z).ravel()) for z in u]
            proxy = [F.softplus(f[mask]) for mask in positive_proxy]
            corrected = [adjusted_negative_risk(w, p, prior) for w, p in zip(weak, proxy, strict=True)]
            active = [n + int(v.detach() == 0.) for n, v in zip(active, corrected, strict=True)]
            weak_risk = torch.stack(corrected).mean()
            loss = .5 * (positive_risk + .65 * explicit_risk + .35 * weak_risk)
        if update == 0:
            initial = float(loss.detach())
        if update == UPDATES - 1:
            final = {"initial": initial, "final_preupdate": float(loss.detach()),
                     "final_ship_risk": float(positive_risk.detach()),
                     "final_explicit_nonship_risk": float(explicit_risk.detach()),
                     "final_weak_risk": None if weak_risk is None else float(weak_risk.detach()),
                     "clipped_updates_by_date": None if prior is None else active}
        loss.backward()
        optimizer.step()
    assert all(t.isfinite().all() for t in head.parameters())
    return head.eval(), final


@torch.inference_mode()
def scores(x, heads):
    return torch.stack([head(x).ravel() for head in heads]).mean(0).numpy().astype("f8")
