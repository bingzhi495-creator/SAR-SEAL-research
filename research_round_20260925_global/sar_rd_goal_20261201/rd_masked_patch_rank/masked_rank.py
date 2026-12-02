"""Train equal-budget residual heads with explicit support for each RD cell."""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rd_texture_residual"))
import rank as shared

ARMS = ("center", "visible", "thinned")
CELL_COUNT = shared.SIDE ** 2
ONLY_CENTER = np.zeros((shared.SIDE, shared.SIDE), bool)
ONLY_CENTER[2, 2] = True
CENTER_SQUARE = np.zeros_like(ONLY_CENTER)
CENTER_SQUARE[1:4, 1:4] = True


def design(score, patches, visible):
    assert visible[:, 2, 2].all()
    power = np.where(visible[:, None], patches, 0.)
    return np.column_stack([score, power.reshape(-1, 2 * CELL_COUNT),
                            visible.reshape(-1, CELL_COUNT)]).astype("f4")


def training_features(score, patches, observed, arm):
    if arm == "center":
        masks = (observed & ONLY_CENTER,) * 3
    elif arm == "visible":
        masks = (observed,) * 3
    else:
        assert arm == "thinned"
        masks = (observed, observed & CENTER_SQUARE, observed & ONLY_CENTER)
    return np.concatenate([design(score, patches, mask) for mask in masks])


def train(data):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    (score, patches, labels, observed), splits = shared.training_examples(
        data, folder=HERE, include_mask=True)
    base = np.tile(score, 3)
    target, weight = shared.targets(np.tile(labels, 3))
    model = {}
    outcomes = {}
    for arm in ARMS:
        raw = training_features(score, patches, observed, arm)
        mean = raw.mean(axis=0)
        scale = np.maximum(raw.std(axis=0), .1)
        model[arm + "_center"] = mean
        model[arm + "_scale"] = scale
        features = shared.standardize(raw, mean, scale)
        outcomes[arm] = {}
        for seed in shared.SEEDS:
            values, diagnostics = shared.train_head(features, base, target, weight, seed)
            model.update({f"{arm}_{seed}_{key}": value for key, value in values.items()})
            outcomes[arm][str(seed)] = diagnostics
    np.savez(data / HERE.name / "weights.npz", **model)
    shared.prior.put("training.json", dict(by_day=splits, unique_candidates=len(score),
        training_rows_per_head=len(base), updates=160, seeds=shared.SEEDS,
        weight_decay=.03, residual_penalty=.025, batch="entire", architectures=outcomes))


def score_day(data, day):
    cache = data / HERE.name
    prior = shared.prior
    meta = prior.get(HERE.parent / "candidate_background_control" / f"scan_{day}.json")
    diagnostics = {}
    scopes = ("full",) if day in prior.EARLY else ("full", "sub")
    with np.load(cache / f"{day}_patches.npz") as values, np.load(cache / "weights.npz") as weights:
        for scope in scopes:
            call = values[f"{scope}_calls"]
            observed = values[f"{scope}_mask"]
            patches = values[f"{scope}_patches"]
            outputs = {"ordinary": call}
            diagnostics[scope] = {}
            for arm in ARMS:
                mask = observed & ONLY_CENTER if arm == "center" else observed
                features = design(call[:, 0], patches, mask)
                features = shared.standardize(features, weights[arm + "_center"],
                                              weights[arm + "_scale"])
                correction = np.mean([shared.predict(features, weights, arm, seed)
                                      for seed in shared.SEEDS], axis=0)
                ranking = call[:, 0] + correction
                order = np.argsort(-ranking, kind="stable")
                outputs[arm] = np.column_stack([ranking[order], call[order, 1:]])
                np.testing.assert_array_equal(outputs[arm][np.argsort(order), 1:], call[:, 1:])
                diagnostics[scope][arm] = dict(
                    abs_correction_50_90_max=np.quantile(np.abs(correction), [.5, .9, 1.]).tolist(),
                    supported=len(call))
            ending = "_sub" if scope == "sub" else ""
            np.savez_compressed(cache / f"{day}{ending}_calls.npz", **outputs)
    prior.put(f"scan_{day}.json", dict(meta, score_check=diagnostics))


def run(stage, data):
    (data / HERE.name).mkdir(exist_ok=True)
    shared.prior.HERE = shared.SCORE.HERE = HERE
    if stage == "calibrate":
        for day in shared.prior.EARLY:
            shared.extract(data, day, folder=HERE, include_mask=True)
        train(data)
        for day in shared.prior.EARLY:
            score_day(data, day)
        shared.SCORE.calibrate(data)
    else:
        lock = HERE / "thresholds.json"
        digest = hashlib.sha256(lock.read_bytes()).digest()
        assert shared.prior.get(lock)["ships"] == 88
        for day in shared.prior.LATER:
            shared.extract(data, day, folder=HERE, include_mask=True)
            score_day(data, day)
        shared.SCORE.evaluate(data)
        assert hashlib.sha256(lock.read_bytes()).digest() == digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "evaluate"))
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    run(args.stage, args.data)
