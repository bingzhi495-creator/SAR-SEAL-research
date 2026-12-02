"""Train equally sized RD residual heads with pointwise and pairwise ranking losses."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rd_texture_residual"))
from rank import original, predict, prior, SCORE, SEEDS, standardize, targets

ARMS = ("pointwise", "all_pairs", "hard_tail")
CHANNELS = 24
STEPS = 160
PENALTY = .06


def data_loss(score, group, weight, arm):
    pos = score[group == 1]
    if arm == "pointwise":
        terms = F.binary_cross_entropy_with_logits(
            score, (group == 1).to(score.dtype), reduction="none")
        return (terms * weight).sum()
    means = []
    for g in (0, 2):
        negatives = score[group == g]
        if arm == "hard_tail":
            negatives = torch.topk(negatives, (len(negatives) + 7) // 8).values
        means.append(F.softplus(negatives[:, None] - pos[None, :]).mean())
    return (2 * means[0] + means[1]) / 3


def data_matrix(score, channels):
    assert channels.shape == (len(score), CHANNELS)
    return np.column_stack((score, channels)).astype("f4")


def training_set(data):
    inputs, groups, summary = [], [], {}
    for day in prior.EARLY:
        anchors, y, weak, _ = prior.samples(day, data)
        with np.load(data / "peak_aligned_identity" / f"{day}_blind.npz", allow_pickle=False) as file:
            all_features = file["features"][:, :CHANNELS].astype("f8")
            lookup = {v.tobytes(): i for i, v in enumerate(all_features)}
            assert len(lookup) == len(all_features)
            chosen = np.vstack((anchors, weak["random"]))
            pick = np.array([lookup[v.tobytes()] for v in chosen])
            assert len(set(pick)) == len(pick)
            base = file["calls"][pick, 0]
        role = np.r_[y.astype(int), np.full(len(weak["random"]), 2)]
        summary[day] = dict(Counter(role.tolist()))
        inputs.append(data_matrix(base, chosen))
        groups.append(role)
    group = np.concatenate(groups)
    assert Counter(group.tolist()) == {0: 68, 1: 122, 2: 190}
    return np.vstack(inputs), group, summary


def fit_one(x, base, group, weight, arm, seed):
    torch.manual_seed(seed)
    network = nn.Sequential(nn.Linear(x.shape[1], 16), nn.Tanh(), nn.Linear(16, 1))
    nn.init.zeros_(network[2].weight)
    nn.init.zeros_(network[2].bias)
    optimizer = torch.optim.AdamW(network.parameters(), lr=.010, weight_decay=.03)
    trail = []
    for _ in range(STEPS):
        optimizer.zero_grad()
        change = network(x).flatten()
        loss = data_loss(base + change, group, weight, arm) + PENALTY * (weight * change.square()).sum()
        loss.backward()
        optimizer.step()
        trail.append(float(loss.detach()))
    assert np.isfinite(trail).all() and trail[-1] < trail[0]
    parameters = {f"layer{i}_{name}": value.detach().numpy()
                  for i, layer in enumerate((network[0], network[2]))
                  for name, value in layer.named_parameters()}
    report = dict(initial_loss=trail[0], final_update_loss=trail[-1],
                  parameters=sum(p.numel() for p in network.parameters()))
    return parameters, report


def train(data):
    prior.HERE = HERE
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, group, by_day = training_set(data)
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), .1)
    _, weight = targets(group)
    features = torch.from_numpy(standardize(x, center, scale))
    base = torch.as_tensor(x[:, 0].copy())
    roles = torch.from_numpy(group)
    saved = dict(center=center, scale=scale)
    reports = {}
    for arm in ARMS:
        reports[arm] = {}
        for seed in SEEDS:
            values, outcome = fit_one(features, base, roles, weight, arm, seed)
            saved.update({f"{arm}_{seed}_{name}": v for name, v in values.items()})
            reports[arm][str(seed)] = outcome
    np.savez(data / HERE.name / "weights.npz", **saved)
    prior.put("training.json", dict(by_day=by_day, trained_candidates=len(group), seeds=SEEDS,
        architectures=reports, weight_decay=.03, residual_penalty=PENALTY, updates=STEPS,
        high_tail_negatives=dict(confirmed=9, weak=24), batch="entire"))


def score_day(data, day):
    cache = data / HERE.name
    sources = data / prior.prior.HERE.name / f"{day}_features.npz"
    diagnostics = {}
    with np.load(sources, allow_pickle=False) as bank, np.load(cache / "weights.npz") as weights:
        for scope in (("full",) if day in prior.EARLY else ("full", "sub")):
            calls = original(day, data, scope)
            features = data_matrix(calls[:, 0], bank[scope + "_features"][:, :CHANNELS])
            x = standardize(features, weights["center"], weights["scale"])
            outputs = {"ordinary": calls}
            diagnostics[scope] = {}
            for arm in ARMS:
                by_seed = [predict(x, weights, arm, seed) for seed in SEEDS]
                residual = np.mean(by_seed, axis=0)
                fused = calls[:, 0] + residual
                sort = np.argsort(-fused, kind="stable")
                outputs[arm] = np.column_stack((fused[sort], calls[sort, 1:]))
                np.testing.assert_array_equal(outputs[arm][np.argsort(sort), 1:], calls[:, 1:])
                diagnostics[scope][arm] = dict(min=float(residual.min()), max=float(residual.max()),
                    quantile_10_50_90=np.quantile(residual, [.1, .5, .9]).tolist())
            suffix = "_sub" if scope == "sub" else ""
            np.savez_compressed(cache / f"{day}{suffix}_calls.npz", **outputs)
    previous = prior.get(HERE.parent / "candidate_background_control" / f"scan_{day}.json")
    prior.put(f"scan_{day}.json", dict(previous, residual_scores=diagnostics))


def run(stage, data):
    prior.HERE = SCORE.HERE = HERE
    (data / HERE.name).mkdir(exist_ok=True)
    if stage == "calibrate":
        train(data)
        for day in prior.EARLY:
            score_day(data, day)
        SCORE.calibrate(data)
    else:
        lock = HERE / "thresholds.json"
        digest = hashlib.sha256(lock.read_bytes()).digest()
        assert prior.get(lock)["ships"] == 88
        for day in prior.LATER:
            score_day(data, day)
        SCORE.evaluate(data)
        assert digest == hashlib.sha256(lock.read_bytes()).digest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("calibrate", "evaluate"))
    cli.add_argument("data", type=Path)
    args = cli.parse_args()
    run(args.stage, args.data)
