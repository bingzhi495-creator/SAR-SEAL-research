"""Restore the original spectral heads and refit without either replay acquisition."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "rd_disjoint_spectral_rank"
ARMS = ("brightness", "zero", "average")
HELD = {("S1A", "034044", "03F3B6", "20200824"), ("S1A", "034292", "03FC65", "20200910")}


def acquisition(product):
    pieces = product.split("_")
    if len(pieces) != 10 or pieces[1:3] != ["IW", "SLC"]:
        raise ValueError("Expected the author Sentinel-1 IW SLC identifier")
    return pieces[0], pieces[7], pieces[8], pieces[5][:8]


def group_training_rows(rows):
    kept, removed = defaultdict(list), defaultdict(list)
    for row in rows:
        key = acquisition(row[0])
        buckets = removed if key in HELD else kept
        buckets[key].append(row)
    return kept, removed


def populations(rows):
    c = Counter(x[2] for x in rows)
    return {"ship": c[1], "explicit_nonship": c[0]}


def product_receipt(groups):
    return {"_".join(key): dict(products=sorted({r[0] for r in rows}), **populations(rows))
            for key, rows in sorted(groups.items())}


def predictions(project, data):
    original = json.loads((SOURCE / "lock.json").read_bytes())
    api = runpy.run_path(str(SOURCE / "study.py"))
    rows, _ = api["training"](project, data)
    kept, removed = group_training_rows(rows)
    fits = [item for group in kept.values() for item in group]
    excluded = [item for group in removed.values() for item in group]
    if (set(removed) != HELD or len(kept) != 8
            or populations(fits) != {"ship": 221, "explicit_nonship": 67}
            or populations(excluded) != {"ship": 44, "explicit_nonship": 19}):
        raise ValueError("The acquired training roster does not match the two-date exclusion")
    reference_products = set(original["model"]["zero"]["train_out_of_fold"]["by_parent"])
    if reference_products != {r[0] for r in rows}:
        raise ValueError("Original source training products could not be reproduced")
    models = {"held_dates": {}, "original_overlap": {}}
    audit = {"held_dates": {}, "original_overlap": {}}
    for arm in ARMS:
        folds = []
        fold_groups = []
        for key, hold in kept.items():
            other = [r for k, bucket in kept.items() if k != key for r in bucket]
            _, fold_predictor = api["fit"](other, arm)
            scores = api["score"](hold, arm, fold_predictor)
            folds.append(scores)
            fold_groups.extend(r[2] for r in hold)
        all_scores = np.concatenate(folds)
        truth = np.asarray(fold_groups)
        if all_scores.shape != truth.shape or not np.isfinite(all_scores).all():
            raise ValueError("Invalid acquisition-disjoint folded scores")
        threshold = api["recall80"](truth, all_scores)
        parameter, model = api["fit"](fits, arm)
        models["held_dates"][arm] = (model, threshold)
        audit["held_dates"][arm] = dict(threshold=threshold, fit_parameter_sha256=sha256(
            parameter.astype("<f8").tobytes()).hexdigest(),
            selected_from_oof_ships=int(((all_scores >= threshold) & (truth == 1)).sum()),
            selected_from_oof_explicit_nonships=int(((all_scores >= threshold) & (truth == 0)).sum()),
            folded_acquisitions=len(folds), fitting_population=populations(fits))
        parameter, model = api["fit"](rows, arm)
        original_arm = original["model"][arm]
        digest = sha256(parameter.astype("<f8").tobytes()).hexdigest()
        if digest != original_arm["model_parameters_sha256"]:
            raise ValueError("Original training-overlap model does not reproduce: " + arm)
        models["original_overlap"][arm] = (model, original_arm["threshold"])
        audit["original_overlap"][arm] = dict(threshold=original_arm["threshold"], fit_parameter_sha256=digest,
                                                fitting_population=populations(rows))
    return models, dict(training_by_acquisition=product_receipt(kept),
                        excluded_by_acquisition=product_receipt(removed), models=audit,
                        held_target_labels_used_for_model_or_threshold=False,
                        formal_confirmation_scored=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("project", "data", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    _, verification = predictions(args.project, args.data)
    args.output.write_bytes((json.dumps(verification, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
