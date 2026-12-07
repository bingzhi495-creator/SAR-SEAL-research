"""Recover conservative discrete near-zero false-alert ceilings from aggregate pAUC."""

from argparse import ArgumentParser
from decimal import Decimal, ROUND_FLOOR, localcontext
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "opensar_iw3_exposure_weighting/receipt.json"
SOURCE_SHA = "11b6e6c24cf537c0fe9735c6e307bf5044fb1dbe2187c6e8c54e5f4bc8b3671e"
ALPHA = Decimal("0.05")
SCORE_ALLOWANCE = Decimal("1e-12")
FALSE_COUNTS = (0, 1, 2)


def ceiling(score, positive, negative, false_budget):
    """Return None when the requested budget falls outside the ROC integral's support."""
    if positive < 1 or negative < 1 or not Decimal(0) <= score <= Decimal(1) or false_budget < 0:
        raise ValueError("Expected a valid rate, two nonempty classes and nonnegative budget")
    with localcontext() as ctx:
        ctx.prec = 50
        left = Decimal(false_budget) / negative
        if left >= ALPHA:
            return None
        chance = ALPHA * ALPHA / 2
        area = (2 * (score + SCORE_ALLOWANCE) - 1) * (ALPHA - chance) + chance
        upper = max(Decimal(0), area) * positive / (ALPHA - left)
        return min(positive, int(upper.to_integral_value(rounding=ROUND_FLOOR)))


def verify_synthetic():
    """Check tied whole-score thresholds using independent sklearn partial AUC."""
    checked = 0
    for positive, negative in ((2, 2), (3, 23), (4, 38), (5, 39)):
        labels = np.r_[np.ones(positive, dtype=bool), np.zeros(negative, dtype=bool)]
        for levels in product(range(3), repeat=positive + min(negative, 3)):
            scores = np.r_[levels, np.zeros(max(negative - 3, 0), dtype=int)]
            score = Decimal(str(roc_auc_score(labels, scores, max_fpr=float(ALPHA))))
            for budget in FALSE_COUNTS:
                result = ceiling(score, positive, negative, budget)
                if result is None:
                    continue
                decisions = [scores >= cutoff for cutoff in np.unique(scores)]
                exact = max([int(np.sum(choice & labels)) for choice in decisions
                             if np.sum(choice & ~labels) <= budget] + [0])
                if result < exact:
                    raise ValueError("A tied whole-score feasible threshold exceeded its ceiling")
                checked += 1
    return checked


def audit():
    raw = SOURCE.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("The published parent aggregate changed")
    results = json.loads(raw, parse_float=Decimal)["results"]
    output = {}
    checked = 0
    for mother, swaths in results.items():
        output[mother] = {}
        for swath, centers in swaths.items():
            output[mother][swath] = {}
            expected = set()
            for center, arms in centers.items():
                cells = {}
                for arm, item in arms.items():
                    observed = item["locked"]["5"]
                    positive, negative = observed["ships"], observed["nonships"]
                    expected.add((positive, negative))
                    row = {}
                    for budget in FALSE_COUNTS:
                        lower = max([p["tp"] for p in item["locked"].values() if p["fp"] <= budget] + [0])
                        upper = ceiling(item["partial_auc_fpr5"], positive, negative, budget)
                        if upper is not None:
                            if lower > upper:
                                raise ValueError("An actual fixed point exceeded its mathematical ceiling")
                            checked += 1
                        row[str(budget)] = {"locked_tp_lower_bound": lower, "score_tp_upper_bound_from_pauc": upper}
                    cells[arm] = {"partial_auc_standardized": str(item["partial_auc_fpr5"]), "by_false_budget": row}
                output[mother][swath][center] = cells
            if len(expected) != 1:
                raise ValueError("The score families or centers used different object denominators")
            positive, negative = expected.pop()
            output[mother][swath]["objects"] = {"ships": positive, "explicit_nonships": negative}
    if set(output) != {"7727", "ABAE"} or checked != 112:
        raise ValueError("Unexpected original scope or supported budgets")
    return {"source": str(SOURCE.relative_to(HERE.parent)), "source_sha256": SOURCE_SHA,
            "fpr_integration_limit": str(ALPHA), "upward_standardized_score_allowance": str(SCORE_ALLOWANCE),
            "fixed_point_inequality_checks": checked, "tied_synthetic_budget_checks": verify_synthetic(),
            "new_waveform_reads": 0, "formal_scored_water_km2": 0, "capabilities": output}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()
    report = json.dumps(audit(), sort_keys=True, indent=2) + "\n"
    if args.output is None:
        print(report, end="")
    else:
        args.output.write_text(report, encoding="utf-8", newline="\n")
