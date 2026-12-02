"""Fit three scores on the same July RD candidates and lock the sea thresholds."""

import argparse
from collections import defaultdict
import hashlib
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "candidate_background_control"))
import fit_and_score as previous

ARMS = ("pointwise", "all_pairs", "upper_tail")
PENALTY = 1 / 396.25


def sample_groups(data, mean, scale):
    joined = defaultdict(list)
    for day in previous.EARLY:
        anchor, is_ship, backgrounds, _ = previous.samples(day, data)
        with np.load(data / "peak_aligned_identity" / f"{day}_blind.npz") as bank:
            known_scores = {}
            for row, score in zip(bank["features"][:, :24].astype("f8"), bank["calls"][:, 0]):
                key = row.tobytes()
                if key in known_scores:
                    assert score == known_scores[key]
                known_scores[key] = score
        for name, rows in zip(("ship", "nonship", "weak"),
                              (anchor[is_ship], anchor[~is_ship], backgrounds["random"])):
            base = np.array([known_scores[row.tobytes()] for row in rows])
            joined[name].append((base, (rows - mean) / scale))
    groups = {name: (np.concatenate([b for b, _ in days]),
                     np.vstack([x for _, x in days])) for name, days in joined.items()}
    assert {name: len(base) for name, (base, _) in groups.items()} == dict(ship=122, nonship=68, weak=190)
    return groups


def loss(weights, groups, arm):
    logits = {name: base + x @ weights for name, (base, x) in groups.items()}
    value = PENALTY * np.dot(weights, weights) / 2
    grad = PENALTY * weights.copy()
    if arm == "pointwise":
        for name, sign, share in (("ship", -1, .4), ("nonship", 1, .4), ("weak", 1, .2)):
            z = sign * logits[name]
            value += share * np.logaddexp(0, z).mean()
            grad += sign * share * (expit(z) @ groups[name][1]) / len(z)
        return value, grad
    ship = logits["ship"]
    for name, share in (("nonship", 2 / 3), ("weak", 1 / 3)):
        neg = logits[name]
        active = np.arange(len(neg))
        if arm == "upper_tail":
            active = np.argsort(-neg, kind="stable")[: (len(neg) + 4) // 5]
        gap = neg[active][None, :] - ship[:, None]
        value += share * np.logaddexp(0, gap).mean()
        probability = expit(gap)
        direction = (probability.sum(axis=0) @ groups[name][1][active]
                     - probability.sum(axis=1) @ groups["ship"][1])
        grad += share * direction / gap.size
    return value, grad


def fit(data):
    with np.load(data / previous.prior.HERE.name / "linear.npz") as prior:
        mean = prior["mean"][:24]
        scale = prior["sd"][:24]
    groups = sample_groups(data, mean, scale)
    parameters = {"mean": mean, "scale": scale}
    records = {}
    for arm in ARMS:
        init = np.zeros(24)
        result = minimize(loss, init, args=(groups, arm), jac=True, method="L-BFGS-B",
                          options=dict(maxiter=1000, ftol=1e-14, gtol=1e-8, maxls=100))
        initial_loss = loss(init, groups, arm)[0]
        # The original score is an admissible solution. Reject a failed or worse fit.
        assert result.success and result.fun < initial_loss
        parameters[arm] = result.x
        records[arm] = dict(initial=float(initial_loss), final=float(result.fun),
                            steps=int(result.nit), loss_evaluations=int(result.nfev),
                            message=str(result.message), residual_norm=float(np.linalg.norm(result.x)))
    np.savez(data / HERE.name / "linear.npz", **parameters)
    report = dict(train_dates=previous.EARLY, seeds="deterministic_zero_start", features=24,
                  penalty=PENALTY, groups={k: len(v[0]) for k, v in groups.items()},
                  tail_group_counts=dict(nonship=14, weak=38), fits=records)
    previous.put("training.json", report)


def apply(day, data):
    cache = data / HERE.name
    scan = previous.get(HERE.parent / "candidate_background_control" / f"scan_{day}.json")
    with np.load(data / previous.prior.HERE.name / f"{day}_features.npz") as bank, \
            np.load(cache / "linear.npz") as w:
        for scope in (("full",) if day in previous.EARLY else ("full", "sub")):
            suffix = "" if scope == "full" else "_sub"
            with np.load(data / previous.OLD.name / f"{day}{suffix}_calls.npz") as source:
                base = source["ordinary"]
            # The source features were written in this candidate order and verified
            # against the original logits when extracted by all_reference_identity.
            assert len(bank[scope + "_features"]) == len(base) == scan["fixed_candidates"][scope]
            x = (bank[scope + "_features"][:, :24].astype("f8") - w["mean"]) / w["scale"]
            scores = {"ordinary": base}
            for arm in ARMS:
                values = base[:, 0] + x @ w[arm]
                order = np.argsort(-values, kind="stable")
                scores[arm] = np.column_stack((values[order], base[order, 1:]))
                assert np.array_equal(scores[arm][np.argsort(order), 1:], base[:, 1:])
            np.savez_compressed(cache / f"{day}{suffix}_calls.npz", **scores)
    previous.put(f"scan_{day}.json", scan)


def main(stage, data):
    (data / HERE.name).mkdir(exist_ok=True)
    previous.HERE = HERE
    score = previous.evaluate_heads
    score.HERE = HERE
    if stage == "july":
        fit(data)
        for day in previous.EARLY:
            apply(day, data)
        score.calibrate(data)
    else:
        file = HERE / "thresholds.json"
        lock = hashlib.sha256(file.read_bytes()).digest()
        assert previous.get(file)["ships"] == 88
        for day in previous.LATER:
            apply(day, data)
        score.evaluate(data)
        assert hashlib.sha256(file.read_bytes()).digest() == lock


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("july", "later"))
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    main(args.stage, args.data)
