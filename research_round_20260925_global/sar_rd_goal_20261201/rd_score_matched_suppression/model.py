"""Fit suppression-only RD ranking on same-day known objects close in score."""

import argparse
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rd_low_false_rank"))
from train import SEEDS, SCORE, original, prior, predict, standardize, training_set

METHODS = ("pointwise", "matched", "permuted")
MAX_PENALTY = 2.5
UPDATES = 160
K = 3


def matched_pairs(scores, roles, day, k=K):
    matched, permuted = [], []
    for number, date in enumerate(np.unique(day)):
        positive = np.flatnonzero((roles == 1) & (day == date))
        negative = np.flatnonzero((roles == 0) & (day == date))
        assert len(positive) >= k > 0 and len(negative)
        distance = np.abs(scores[negative, None] - scores[None, positive])
        near = positive[np.argsort(distance, kind="stable", axis=1)[:, :k]].ravel()
        shuffle = np.random.default_rng(2717 + number).permutation(near)
        anchors = np.repeat(negative, k)
        matched.extend(zip(anchors, near, strict=True))
        permuted.extend(zip(anchors, shuffle, strict=True))
    return np.asarray(matched, dtype=int), np.asarray(permuted, dtype=int)


def penalty(raw):
    return MAX_PENALTY * torch.sigmoid(raw)


def loss_data(score, role, method, pairs):
    if method == "pointwise":
        return (F.softplus(-score[role == 1]).mean() + F.softplus(score[role == 0]).mean()) / 2
    negative, positive = pairs.T
    return F.softplus(score[negative] - score[positive]).mean()


def fit(x, baseline, roles, method, pairs, seed, primary=loss_data):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(x.shape[1], 16), nn.Tanh(), nn.Linear(16, 1))
    nn.init.zeros_(model[2].weight)
    nn.init.constant_(model[2].bias, math.log(.02 / .98))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.010, weight_decay=.03)
    trace = []
    for _ in range(UPDATES):
        optimizer.zero_grad()
        deduction = penalty(model(x).flatten())
        score = baseline - deduction
        objective = primary(score, roles, method, pairs)
        objective = objective + .10 * deduction[roles == 1].mean()
        objective = objective + .10 * deduction[roles == 2].mean() + .03 * deduction.square().mean()
        objective.backward()
        optimizer.step()
        trace.append(float(objective.detach()))
    assert np.isfinite(trace).all() and trace[-1] < trace[0]
    params = {f"layer{i}_{k}": v.detach().numpy()
              for i, layer in enumerate((model[0], model[2])) for k, v in layer.named_parameters()}
    return params, dict(initial_loss=trace[0], final_update_loss=trace[-1],
                        parameters=sum(p.numel() for p in model.parameters()))


def original_difference(scores, pairs):
    return np.abs(scores[pairs[:, 0]] - scores[pairs[:, 1]])


def training(data):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    feature, role, counts = training_set(data)
    day = np.repeat(prior.EARLY, [sum(counts[d].values()) for d in prior.EARLY])
    assert len(day) == len(role)
    for d in prior.EARLY:
        assert {k: int(np.count_nonzero((role == k) & (day == d))) for k in counts[d]} == counts[d]
    baseline = feature[:, 0].copy()
    matched, permuted = matched_pairs(baseline, role, day)
    assert len(matched) == K * int((role == 0).sum())
    diagnostic = {}
    for d in prior.EARLY:
        where = day[matched[:, 0]] == d
        diagnostic[d] = dict(pair_count=int(where.sum()), same_pairs=int(np.sum(
            matched[where, 1] == permuted[where, 1])))
        for name, pairs in (("matched", matched), ("permuted", permuted)):
            delta = original_difference(baseline, pairs[where])
            diagnostic[d][name] = dict(mean=float(delta.mean()),
                median_p90_max=np.quantile(delta, [.5, .90, 1.]).tolist(),
                within_quarter_logit=int((delta <= .25).sum()))
    mean = feature.mean(axis=0)
    scale = np.maximum(feature.std(axis=0), .1)
    keep = dict(mean=mean, scale=scale)
    architecture = {}
    x = torch.from_numpy(standardize(feature, mean, scale))
    labels = torch.from_numpy(role)
    scores = torch.from_numpy(baseline)
    pairs_by = {"matched": torch.from_numpy(matched), "permuted": torch.from_numpy(permuted)}
    for method in METHODS:
        architecture[method] = {}
        for seed in SEEDS:
            fixed, outcome = fit(x, scores, labels, method, pairs_by.get(method), seed)
            keep.update({f"{method}_{seed}_{k}": v for k, v in fixed.items()})
            architecture[method][str(seed)] = outcome
    np.savez(data / HERE.name / "weights.npz", **keep)
    prior.put("training.json", dict(training_by_date=counts, features=feature.shape[1],
        known_object_pairing=diagnostic, updates=UPDATES, seeds=SEEDS, architecture=architecture,
        initial_penalty=.05, maximum_penalty=MAX_PENALTY, batch="complete"))


def replay(data, day):
    cache = data / HERE.name
    sources = data / prior.prior.HERE.name / f"{day}_features.npz"
    diagnostics = {}
    with np.load(sources, allow_pickle=False) as source, np.load(cache / "weights.npz") as model:
        for scope in (("full",) if day in prior.EARLY else ("full", "sub")):
            base = original(day, data, scope)
            channels = source[scope + "_features"][:, :24]
            features = np.column_stack((base[:, 0], channels)).astype("f4")
            x = standardize(features, model["mean"], model["scale"])
            models = {"ordinary": base}
            diagnostics[scope] = {}
            for method in METHODS:
                deduction = np.mean([MAX_PENALTY * expit(predict(x, model, method, seed))
                                     for seed in SEEDS], axis=0)
                assert (deduction >= 0).all() and deduction.max() <= MAX_PENALTY
                score = base[:, 0] - deduction
                assert (score <= base[:, 0]).all()
                order = np.argsort(-score, kind="stable")
                models[method] = np.column_stack((score[order], base[order, 1:]))
                np.testing.assert_array_equal(models[method][np.argsort(order), 1:], base[:, 1:])
                diagnostics[scope][method] = dict(
                    penalty_min_p25_p50_p90_max=np.quantile(deduction, [0., .25, .5, .9, 1.]).tolist())
            suffix = "_sub" if scope == "sub" else ""
            np.savez_compressed(cache / f"{day}{suffix}_calls.npz", **models)
    existing = prior.get(HERE.parent / "candidate_background_control" / f"scan_{day}.json")
    prior.put(f"scan_{day}.json", dict(existing, suppression=diagnostics))


def run(stage, data):
    (data / HERE.name).mkdir(exist_ok=True)
    prior.HERE = SCORE.HERE = HERE
    if stage == "calibrate":
        training(data)
        for day in prior.EARLY:
            replay(data, day)
        SCORE.calibrate(data)
    else:
        lock = HERE / "thresholds.json"
        digest = hashlib.sha256(lock.read_bytes()).hexdigest()
        assert prior.get(lock)["ships"] == 88
        for day in prior.LATER:
            replay(data, day)
        SCORE.evaluate(data)
        assert hashlib.sha256(lock.read_bytes()).hexdigest() == digest
        prior_result = prior.get(HERE.parent / "rd_low_false_rank" / "pooled.json")
        new_result = prior.get(HERE / "pooled.json")
        assert all(new_result[s]["models"]["ordinary"] == v["models"]["ordinary"]
                   for s, v in prior_result.items())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("calibrate", "evaluate"))
    cli.add_argument("data", type=Path)
    args = cli.parse_args()
    run(args.stage, args.data)
