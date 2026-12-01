"""Compare the frozen score, VH-only features and paired VV/VH features on identical power-only proposals."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "polarimetric_rerank"))
from rerank_physics import FIELDS, ap, extract, fit, replace_scores, score, training_targets


def main(args):
    records = json.loads(args.records.read_text())
    train = json.loads(args.train_boxes.read_text())
    keys = sorted(train, key=int)
    owner = {row["id"]: row["scene"] for row in records}
    scenes = sorted(set(owner.values()))
    if len(keys) != 240 or len(scenes) != 10 or set(keys) != set(owner):
        raise ValueError("Expected 10 training flights with 240 admitted charts")
    x, valid, owners = extract(keys, train, args.vv_train, args.vh_train)
    # Use VH's own positive-pixel mask for the single-polarization ablation.
    # Giving the extractor VH twice cannot import any VV pixels or validity information.
    x_vh, valid_vh, vh_owner = extract(keys, train, args.vh_train, args.vh_train)
    if not np.array_equal(owners, vh_owner):
        raise ValueError("Mismatched candidate order across polarization controls")
    original = np.concatenate([train[k]["scores"] for k in keys])
    labels = training_targets(records, train)
    role = np.concatenate([labels[k] for k in keys])
    groups = np.array([owner[k] for k in owners])
    columns = {"vh": [i for i, field in enumerate(FIELDS) if i < 3 or field.startswith("vh_")],
               "dual": list(range(len(FIELDS)))}
    if len(columns["vh"]) != 7 or len(columns["dual"]) != 13:
        raise ValueError("Prespecified feature sets differ")
    data_by_mode = {"vh": (x_vh[:, columns["vh"]], valid_vh), "dual": (x, valid)}
    folds = {}
    for scene in scenes:
        held = groups == scene
        selected_keys = [k for k in keys if owner[k] == scene]
        selected_rows = [r for r in records if r["scene"] == scene]
        values = {"original": ap(selected_rows, train)}
        for mode, (data, available) in data_by_mode.items():
            scaler, model = fit(data, role, available & ~held)
            probabilities = score(data[held], scaler, model, original[held], available[held])
            values[mode] = ap(selected_rows, replace_scores(selected_keys, train, probabilities))
        folds[scene] = values
    means = {mode: float(np.mean([vals[mode] for vals in folds.values()])) for mode in ("original", "vh", "dual")}
    winner = "dual" if means["dual"] - means["original"] >= .005 else "original"
    models = {mode: fit(data, role, available) for mode, (data, available) in data_by_mode.items()}
    report = dict(training_charts=len(keys), training_candidates=len(x), train_roles=dict(Counter(role)),
                  training_invalid_rings=int((~valid).sum()), training_invalid_vh_rings=int((~valid_vh).sum()),
                  folds=folds, macro_ap=means, selected=winner,
                  dual_fold_improvements_vs_original=sum(v["dual"] > v["original"] for v in folds.values()),
                  dual_fold_improvements_vs_vh=sum(v["dual"] > v["vh"] for v in folds.values()),
                  coefficients={mode: dict(zip([FIELDS[j] for j in columns[mode]], models[mode][1].coef_[0]))
                                for mode in columns},
                  intercepts={mode: float(models[mode][1].intercept_[0]) for mode in columns})
    args.summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print("Train-only lock", means, winner, flush=True)
    val = json.loads(args.val_boxes.read_text())
    ids = sorted(val, key=int)
    if len(ids) != 311 or set(ids) & set(keys):
        raise ValueError("Unexpected validation charts")
    xv, ok, val_owners = extract(ids, val, args.vv_val, args.vh_val)
    single, ok_single, single_owner = extract(ids, val, args.vh_val, args.vh_val)
    if not np.array_equal(val_owners, single_owner):
        raise ValueError("Mismatched validation candidate order")
    orig = np.concatenate([val[k]["scores"] for k in ids])
    for mode, data, available in (("vh", single[:, columns["vh"]], ok_single), ("dual", xv, ok)):
        values = score(data, *models[mode], orig, available)
        pred = replace_scores(ids, val, values)
        if any(pred[k]["boxes"] != val[k]["boxes"] for k in ids):
            raise ValueError("Changed proposal coordinates")
        (args.predictions / (mode + ".json")).write_text(json.dumps(pred, separators=(",", ":")), encoding="utf8")
    report.update(validation_charts=len(ids), validation_candidates=len(xv), validation_invalid_rings=int((~ok).sum()),
                  validation_invalid_vh_rings=int((~ok_single).sum()))
    args.summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print("Validation candidates", len(xv), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("records", "train-boxes", "val-boxes", "vh-train", "vv-train", "vv-val", "vh-val", "predictions", "summary"):
        p.add_argument("--" + n, required=True, type=Path)
    main(p.parse_args())
