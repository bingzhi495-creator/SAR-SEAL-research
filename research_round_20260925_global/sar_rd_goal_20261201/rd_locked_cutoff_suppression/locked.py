"""Train a suppression-only head around the original locked engineering threshold."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rd_score_matched_suppression"))
import model

WEIGHTS = {"protect_two": 2., "protect_eight": 8.}


def train(data):
    threshold_file = HERE.parent / "dense_polar_channels" / "thresholds.json"
    cutoff = model.prior.get(threshold_file)["locks"]["aligned"]["cal_recall80"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    feature, role, dates = model.training_set(data)
    mean = feature.mean(axis=0)
    scale = np.maximum(feature.std(axis=0), .1)
    label = torch.from_numpy(role)
    x = torch.from_numpy(model.standardize(feature, mean, scale))
    original = torch.from_numpy(feature[:, 0].copy())
    was_reported = original >= cutoff
    boats = (label == 1) & was_reported
    nonships = (label == 0) & was_reported
    assert boats.any() and nonships.any()
    buffer = torch.minimum(.5 * (original[boats] - cutoff), torch.full_like(original[boats], .1))

    def operating_loss(score, unused_roles, name, unused_pairs):
        keep = F.softplus((cutoff + buffer - score[boats]) / .15).mean()
        reject = F.softplus((score[nonships] - cutoff + .10) / .15).mean()
        return (WEIGHTS[name] * keep + reject) / (1. + WEIGHTS[name])

    reports = {}
    saved = dict(mean=mean, scale=scale)
    for arm in WEIGHTS:
        reports[arm] = {}
        for seed in model.SEEDS:
            values, summary = model.fit(x, original, label, arm, None, seed, primary=operating_loss)
            saved.update({f"{arm}_{seed}_{k}": v for k, v in values.items()})
            reports[arm][str(seed)] = summary
    np.savez(data / HERE.name / "weights.npz", **saved)
    model.prior.put("training.json", dict(early_reference_roles=dates, reference_logit=cutoff,
        previously_reported_training_boats=int(boats.sum()), previously_reported_training_nonships=int(nonships.sum()),
        protection_weights=WEIGHTS, architecture=reports, seeds=model.SEEDS,
        updates=model.UPDATES, maximum_penalty=model.MAX_PENALTY))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("calibrate", "evaluate"))
    cli.add_argument("data", type=Path)
    args = cli.parse_args()
    model.HERE = HERE
    model.METHODS = tuple(WEIGHTS)
    model.training = train
    model.run(args.stage, args.data)
