"""Decompose feature-label association across the four auxiliary development acquisitions."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


FEATURES = {"true_phase": 1, "incoherent": 3}
DATES = ("20200511", "20200514", "20200706", "20200719")


def inputs(root):
    banks = {}
    for date in DATES:
        with np.load(root / f"{date}_train.npz", allow_pickle=False) as bank:
            calls, all_features, ship, nominal = (bank[k] for k in ("calls", "features", "is_ship", "nominal"))
        assert calls.shape == (len(ship), 3) and all_features.shape == (len(ship), 4)
        assert ship.dtype == nominal.dtype == np.bool_ and ship.shape == nominal.shape
        assert np.isfinite(calls[:, 0]).all() and np.isfinite(all_features).all()
        banks[date] = (calls[:, 0], all_features[:, list(FEATURES.values())], ship, nominal)
    return banks


def auc(ship_values, other_values):
    if not (len(ship_values) and len(other_values)):
        return None
    other_values = np.sort(other_values)
    left = np.searchsorted(other_values, ship_values, side="left")
    right = np.searchsorted(other_values, ship_values, side="right")
    return float(np.mean((left + right) / (2.0 * len(other_values))))


def pair_by_score(score, ship, support):
    positive = np.flatnonzero(ship & support)
    negative = np.flatnonzero(~ship & support)
    if not (len(positive) and len(negative)):
        return positive[:0], negative[:0]
    differences = np.abs(score[positive, None] - score[None, negative])
    invalid = len(positive) + 2.
    costs = np.full((len(positive), len(negative) + len(positive)), invalid)
    costs[:, :len(negative)] = np.where(differences <= .15, differences, invalid * 2)
    rows, columns = linear_sum_assignment(costs)
    keep = columns < len(negative)
    pos, neg = positive[rows[keep]], negative[columns[keep]]
    assert (np.abs(score[pos] - score[neg]) <= .15).all()
    assert len(np.unique(pos)) == len(np.unique(neg)) == len(pos)
    return pos, neg


def support_diagnostics(bank, mask):
    score, features, ship, nominal = bank
    pairs = [pair_by_score(score, ship, mask & (nominal == state)) for state in (False, True)]
    pos, neg = (np.concatenate(indices) for indices in zip(*pairs))
    directions = features[pos] - features[neg]
    return {
        "known_ship": int((ship & mask).sum()),
        "known_explicit_nonship": int((~ship & mask).sum()),
        "matched_pairs": len(pos),
        "features": {
            name: {
                "auc": auc(features[ship & mask, index], features[~ship & mask, index]),
                "matched_ship_scores_higher": int((directions[:, index] > 0).sum()),
                "matched_ties": int((directions[:, index] == 0).sum()),
            }
            for index, name in enumerate(FEATURES)
        },
    }


def sampling_weights(banks, scheme):
    all_ship = np.concatenate([item[2] for item in banks.values()])
    if scheme == "pooled_class_balanced":
        return np.where(all_ship, .5 / all_ship.sum(), .5 / (~all_ship).sum())
    counts = {is_ship: sum(np.any(item[2] == is_ship) for item in banks.values())
              for is_ship in (False, True)}
    weights = []
    for _, _, ship, _ in banks.values():
        local = np.zeros(len(ship))
        for is_ship in (False, True):
            same = ship == is_ship
            if same.any():
                local[same] = .5 / counts[is_ship] / same.sum()
        weights.extend(local)
    return np.asarray(weights)


def decompose(banks, scheme):
    weights = sampling_weights(banks, scheme)
    assert np.isclose(weights.sum(), 1.)
    features = np.concatenate([b[1] for b in banks.values()])
    y = np.concatenate([b[2] for b in banks.values()])
    average = weights @ features
    average_label = weights @ y
    assert np.isclose(average_label, .5)
    total = (weights * (y - average_label)) @ (features - average)
    cursor = 0
    within = np.zeros(features.shape[1])
    between = within.copy()
    day_terms = {}
    for day, (_, group_features, ship, _) in banks.items():
        group_weights = weights[cursor:cursor + len(ship)]
        cursor += len(ship)
        mass = group_weights.sum()
        day_features = group_weights @ group_features / mass
        day_label = group_weights @ ship / mass
        day_within = (group_weights * (ship - day_label)) @ (group_features - day_features)
        day_between = mass * (day_label - average_label) * (day_features - average)
        within += day_within
        between += day_between
        day_terms[day] = {
            "weight": float(mass),
            "ship_fraction": float(day_label),
            "within_contribution_db": {key: float(value) for key, value in zip(FEATURES, day_within)},
            "between_contribution_db": {key: float(value) for key, value in zip(FEATURES, day_between)},
        }
    np.testing.assert_allclose(total, within + between, atol=1e-12, rtol=1e-12)
    return {
        "features": {key: {"total_db": float(total[i]), "within_day_db": float(within[i]),
                           "between_day_db": float(between[i])} for i, key in enumerate(FEATURES)},
        "by_day": day_terms,
    }


def analyze(root):
    banks = inputs(root)
    both_classes = {day: bank for day, bank in banks.items() if np.any(bank[2]) and not np.all(bank[2])}
    without_may14 = {day: bank for day, bank in banks.items() if day != "20200514"}
    return {
        "scope": "Four auxiliary development acquisitions and selected references with complete 256-pulse support.",
        "pairing": "Within day and nominal support state, one-to-one with absolute RD score difference at most 0.15.",
        "covariance": "Covariance of raw contrast in dB with a binary known-ship indicator. Each class has mass 0.5.",
        "per_day": {
            day: {
                "all_support": support_diagnostics(bank, np.ones(len(bank[2]), dtype=bool)),
                "nominal": support_diagnostics(bank, bank[3]),
                "non_nominal": support_diagnostics(bank, ~bank[3]),
            }
            for day, bank in banks.items()
        },
        "all_dates_class_balanced": decompose(banks, "pooled_class_balanced"),
        "all_dates_equal_by_day_within_each_class": decompose(banks, "equal_dates"),
        "two_class_dates_equal_weight": decompose(both_classes, "equal_dates"),
        "without_may14_class_balanced": decompose(without_may14, "pooled_class_balanced"),
        "formal_confirmation_scored": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("banks", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    result = analyze(args.banks)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
