"""Fit equal-capacity, unbounded residual heads to operating-band pairs."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tail import centered_scene_risk, tail_loss

PUBLIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PUBLIC / "west_paired_identity_distill"))
from student import EARLY, SEEDS, STEPS, WEIGHTS, audit, labelled, read_rd

MAY = ("20200511", "20200514")
ARMS = {
    "july_pooled": (False, False, False),
    "expanded_pooled": (True, False, False),
    "expanded_scene": (True, True, False),
    "expanded_scene_original_score": (True, True, True),
}


def design(calls, patches, support):
    assert patches.shape == (len(calls), 2, 5, 5)
    assert support.shape == (len(calls), 5, 5) and support.dtype == bool
    return np.column_stack([calls[:, 0], patches.reshape(len(calls), -1),
                            support.reshape(len(calls), -1)]).astype("f4")


def may_samples(data, day):
    measured_file = audit.ordinary(data / "west_early_extreme_rank" / f"{day}_patches.npz")
    reference_file = audit.ordinary(data / "early_native_candidate_pool" / f"{day}_train.npz")
    with np.load(measured_file, allow_pickle=False) as m, np.load(reference_file, allow_pickle=False) as s:
        calls, patches, support = (m[f"train_{name}"] for name in ("calls", "patches", "mask"))
        np.testing.assert_array_equal(s["calls"], calls)
        roles = np.where(s["is_ship"], 2, 1)
    assert (patches * ~support[:, None] == 0).all() and np.isfinite(patches).all()
    ready = support[:, 2, 2]
    counts = np.bincount(roles[ready], minlength=3)
    assert counts[1] >= 4 and counts[2] >= 4
    return (design(calls[ready], patches[ready], support[ready]), roles[ready]), dict(
        previous_admitted_objects=len(roles), measured_objects=int(ready.sum()),
        labels_by_role=counts.tolist(), missing_center_by_role=np.bincount(roles[~ready], minlength=3).tolist(),
        all_current_proposals_from_registered_public_roster=True)


def cohort(data, project, expand):
    samples, data_note, july_all = {}, {}, []
    for day in EARLY:
        calls, x = read_rd(data, day, "train")
        rows, roles, notes = labelled(data, project, day, calls)
        samples[day] = x[rows], roles
        data_note[day] = notes
        july_all.append(x)
    if expand:
        for day in MAY:
            samples[day], data_note[day] = may_samples(data, day)
    july_matrix = np.concatenate(july_all)
    return samples, data_note, july_matrix.mean(0), np.maximum(july_matrix.std(0), .1)


def normalize(raw, center, scale, raw_only=False):
    x = ((raw - center) / scale).clip(-5, 5)
    if raw_only:
        x[:, 1:] = 0.
    return torch.from_numpy(x)


def fit_head(samples, center, scale, shuffle_seed, *, scene_risk, score_only):
    ordered = np.concatenate([x for x, _ in samples.values()])
    x = normalize(ordered, center, scale, score_only)
    role = torch.from_numpy(np.concatenate([role for _, role in samples.values()]))
    base = torch.from_numpy(ordered[:, 0])
    balance = torch.as_tensor(WEIGHTS[role.numpy()] / np.bincount(role)[role], dtype=torch.float32)
    slices = {}
    start = 0
    for day, (local, y) in samples.items():
        end = start + len(local)
        if np.count_nonzero(y == 1) >= 4:
            slices[day] = slice(start, end)
        start = end
    assert start == len(base)
    original = {day: tail_loss(base[sl], role[sl]) for day, sl in slices.items()}
    # For two July datasets the second has only two explicit negatives.
    use_scenes = scene_risk and len(slices) > 1
    torch.manual_seed(shuffle_seed)
    model = nn.Sequential(nn.Linear(x.shape[1], 16), nn.Tanh(), nn.Linear(16, 1))
    nn.init.zeros_(model[2].weight)
    nn.init.zeros_(model[2].bias)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.03)
    history = []

    def correction(z):
        return model(z).flatten()

    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        delta = correction(x)
        pred = base + delta
        pooled = tail_loss(pred, role)
        rank = pooled
        if use_scenes:
            excess = torch.stack([tail_loss(pred[s], role[s]) - original[k] for k, s in slices.items()])
            rank = .5 * pooled + .5 * (centered_scene_risk(excess) + torch.stack(list(original.values())).mean())
        point = balance @ F.binary_cross_entropy_with_logits(pred, (role == 2).float(), reduction="none")
        objective = rank + .25 * point + .025 * delta.square().mean()
        objective.backward()
        optimizer.step()
        history.append(float(objective.detach()))
    assert np.isfinite(history).all() and history[-1] < history[0]
    model.eval()
    with torch.no_grad():
        delta = correction(x)
        final = base + delta
        by_day = {k: {"original": float(original[k]), "after": float(tail_loss(final[s], role[s]))}
                  for k, s in slices.items()}
    return model, dict(start=history[0], last=history[-1], scene_branch_active=use_scenes,
                       points=len(role), training_delta_range=[float(delta.min()), float(delta.max())],
                       train_scene_pair_losses=by_day, parameters=sum(p.numel() for p in model.parameters()))


def fit(data, project, expand=True):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    records, notes, center, scale = cohort(data, project, expand)
    model, reports = {}, {}
    for name, (with_may, robust, just_score) in ARMS.items():
        if with_may and not expand:
            continue
        use = records if with_may else {k: records[k] for k in EARLY}
        heads = []
        receipts = {}
        for seed in SEEDS:
            net, receipt = fit_head(use, center, scale, seed, scene_risk=robust, score_only=just_score)
            heads.append(net)
            receipts[str(seed)] = receipt
        model[name], reports[name] = heads, receipts
    return (model, center, scale), dict(cohorts=notes, seeds=list(SEEDS), steps=STEPS,
                                       trained_with_may=expand, per_arm=reports)


@torch.no_grad()
def scores(model, calls, rd):
    heads, center, scale = model
    full = normalize(rd, center, scale)
    raw = normalize(rd, center, scale, True)
    out = {"original": calls}
    for name, nets in heads.items():
        inputs = raw if ARMS[name][2] else full
        adjustment = torch.stack([net(inputs).flatten() for net in nets]).mean(0).numpy()
        result = calls.copy()
        result[:, 0] += adjustment
        assert np.isfinite(result).all()
        out[name] = result
    return out
