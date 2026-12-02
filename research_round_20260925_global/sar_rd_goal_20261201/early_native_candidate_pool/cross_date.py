"""Hold out each early development pass when fitting the fixed two-input gate."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "echo_spatial_shape"))
from shape_stage import phase, predict, train_gate

EXPECTED = {"20200511": (48, 14), "20200514": (79, 37),
            "20200706": (15, 3), "20200719": (18, 0)}
COLUMNS = {"true_phase_plus_incoherent": (1, 3),
           "reverse_phase_plus_incoherent": (2, 3)}
ARMS = ("rd", *COLUMNS)


def load(folder, day):
    with np.load(folder / f"{day}_train.npz", allow_pickle=False) as entry:
        rd = entry["calls"][:, 0]
        features = entry["features"]
        ships = entry["is_ship"]
        nominal = entry["nominal"]
    assert rd.ndim == ships.ndim == nominal.ndim == 1 and ships.dtype == nominal.dtype == bool
    assert features.shape == (len(rd), 4) and len(rd) == len(ships) == len(nominal)
    assert np.isfinite(rd).all() and np.isfinite(features).all() and np.all(np.diff(rd) <= 0)
    assert (int(ships.sum()), int((~ships).sum())) == EXPECTED[day]
    return rd, features, ships, nominal


def support(ships):
    return dict(ship=int(ships.sum()), explicit_nonship=int((~ships).sum()))


def passing(scores, ships, cutoff):
    accepted = scores >= cutoff
    positives, negatives = accepted[ships], accepted[~ships]
    return dict(passing_ship=int(positives.sum()), passing_explicit_nonship=int(negatives.sum()),
                ship_pass_fraction=float(positives.mean()) if positives.size else None,
                nonship_pass_fraction=float(negatives.mean()) if negatives.size else None)


def measure(train, test, train_targets, test_targets, pairs):
    assert train_targets.any() and (~train_targets).any()
    rank = math.ceil(.95 * train_targets.sum())
    ship95 = np.sort(train[train_targets])[-rank]
    none_negative = np.nextafter(train[~train_targets].max(), np.inf)
    deltas = test[pairs[:, 0]] - test[pairs[:, 1]]
    both_labels = test_targets.any() and (~test_targets).any()
    train_ship95 = passing(train, train_targets, ship95)
    held_zero = None
    if both_labels:
        cutoff = np.nextafter(test[~test_targets].max(), np.inf)
        held_zero = passing(test, test_targets, cutoff)
    return dict(
        average_precision=float(average_precision_score(test_targets, test)) if both_labels else None,
        auroc=float(roc_auc_score(test_targets, test)) if both_labels else None,
        within_date_matched_pairs=dict(total=len(deltas), wins=int((deltas > 0).sum()),
                                       ties=int((deltas == 0).sum()), losses=int((deltas < 0).sum())),
        at_training_ship95=dict(train=train_ship95, heldout=passing(test, test_targets, ship95)),
        training_ship95_and_zero_explicit_nonship_feasible=(train_ship95["passing_explicit_nonship"] == 0),
        heldout_posthoc_max_at_zero_explicit_nonship=held_zero,
        at_training_zero_explicit_nonship=dict(
            train=passing(train, train_targets, none_negative),
            heldout=passing(test, test_targets, none_negative)),
    )


def analyze(folder):
    all_days = {day: load(folder, day) for day in EXPECTED}
    report = {
        "scope": "admitted known classes at the fixed blind-candidate threshold with a complete native 13-point stencil",
        "fitted_models": "same class-balanced L2 logistic gate and same two-feature capacity",
        "thresholds": "selected in the three training days, applied unchanged to the held-out day",
        "pairing": "within held-out day, no reuse and abs(RD-score difference)<=0.15; beam unavailable",
        "july19_proposal_checkpoint_previously_saw_other_blocks_on_same_acquisition": True,
        "formal_confirmation_scored": False,
        "folds": {},
    }
    for held_day, (test_rd, test_features, test_targets, nominal) in all_days.items():
        rows = [data for day, data in all_days.items() if day != held_day]
        train_rd, train_features, train_targets, _ = (np.concatenate(x) for x in zip(*rows, strict=True))
        test_roles = np.where(test_targets, "tp", "explicit_nonship")
        pairs = phase.pairs(test_roles, np.ones(len(test_rd), dtype=bool),
                            np.zeros(len(test_rd), dtype=int), test_rd)
        assert np.unique(pairs.ravel()).size == pairs.size
        arm_scores = {"rd": (train_rd, test_rd)}
        for arm, columns in COLUMNS.items():
            first, last = train_features[:, columns], test_features[:, columns]
            gate = train_gate(first, train_targets)
            arm_scores[arm] = (predict(first, gate), predict(last, gate))
        report["folds"][held_day] = dict(
            train_support=support(train_targets), heldout_support=support(test_targets),
            heldout_nominal_support=support(test_targets[nominal]),
            arms={arm: measure(*scores, train_targets, test_targets, pairs)
                  for arm, scores in arm_scores.items()},
        )
    macro = {}
    for arm in ARMS:
        rows = [fold["arms"][arm] for fold in report["folds"].values()]
        macro[arm] = {key: float(np.mean([r[key] for r in rows if r[key] is not None]))
                      for key in ("average_precision", "auroc")}
        macro[arm]["within_date_matched_pairs"] = {
            key: sum(r["within_date_matched_pairs"][key] for r in rows)
            for key in ("total", "wins", "ties", "losses")}
    report["three_dates_two_class_macro_and_pair_sums"] = macro
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", default=HERE / "cross_date.json", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(analyze(args.folder), indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
