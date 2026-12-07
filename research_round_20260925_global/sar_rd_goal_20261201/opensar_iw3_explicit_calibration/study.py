"""Freeze thresholds with and without a geographically reserved IW3 known-nonship cohort."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
BASE = runpy.run_path(str(HERE.parent / "opensar_iw3_score_pair_frontier/study.py"))
EXP, GEO = BASE["EXP"], BASE["GEO"]
CNN, CONCENTRATION = BASE["NAMES"][:2]
UNION = f"{CNN}__{CONCENTRATION}__or"
REGISTRY = GEO["INTAKE"]
CALIBRATION_TAG = "EA99"
TREATMENTS = ("author", "author_and_iw3", "iw3_only")


def partition(project, intake, validation):
    tags = GEO["HOLD"]
    labels = REGISTRY["label_map"](project)
    ea = GEO["geometry_union"](label for label in labels.values() if REGISTRY["product"](label).endswith(CALIBRATION_TAG))
    val = GEO["geometry_union"](validation.values())
    picked = {"fit_original": [], "fit_additional": [], "cal": {}, "held": []}
    overlap = Counter()
    for rows, field in ((intake.original, "fit_original"), (intake.added, "fit_additional")):
        for row in rows:
            tag = row.product[-4:]
            if tag in tags:
                picked["held"].append(row)
            elif tag == CALIBRATION_TAG:
                if row.identity in picked["cal"]:
                    raise ValueError("Calibration source identifier repeated")
                picked["cal"][row.identity] = row
            else:
                foot = GEO["geometry_union"]([labels[row.chip]])
                if ea.intersects(foot):
                    overlap[field] += 1
                else:
                    picked[field].append(row)
    all_fit = picked["fit_original"] + picked["fit_additional"]
    if not all_fit or not picked["fit_additional"]:
        raise ValueError("Spatial exclusion leaves no fitting reference")
    fit_geometry = GEO["geometry_union"](labels[r.chip] for r in all_fit)
    held_geometry = GEO["geometry_union"](label for label in labels.values() if REGISTRY["product"](label)[-4:] in tags)
    if ea.intersects(fit_geometry) or held_geometry.intersects(ea) or held_geometry.intersects(val):
        raise ValueError("Fitting, new threshold and internal evaluation roles overlap improperly")
    ea_check = Counter((r.swath, r.role) for r in picked["cal"].values())
    if ea_check["3", 0] != 64:
        raise ValueError("Published EA99 IW3 explicit-nonship support did not reproduce")
    return picked, {
        "overlapping_non_ea_fit_rows_excluded": dict(overlap),
        "fitting_ea_footprint_overlap": False, "author_val_ea_footprint_overlap": ea.intersects(val),
        "internal_held_ea_or_author_val_overlap": False,
        "fitting_mothers_after_spatial_exclusions": sorted({r.product[-4:] for r in all_fit}),
        "ea_counts_by_swath_and_role": {f"IW{k[0]}_{'ship' if k[1] else 'nonship'}": v for k, v in sorted(ea_check.items())},
    }


def learn(old, added):
    measured = [r.features(EXP["callback"]) for r in old]
    extra = [r.features(EXP["callback"]) for r in added]
    manual = np.stack([r[3]["zero"] for r in measured])
    mean, std = manual.mean(axis=0), manual.std(axis=0)
    std[std < 1e-8] = 1.0
    x, hand = EXP["tensors"](measured + extra, mean, std)
    expected = torch.tensor([1.0] * 16 + [0.0] * 16)
    outputs, ledger = [], []
    for seed in EXP["SEEDS"]:
        batch = EXP["exposure_plans"](measured, extra, seed)["equal_object"]
        torch.manual_seed(seed)
        model = EXP["MODEL"]["SpectrumHead"](True)
        seen = EXP["digest"](model)
        params = sum(w.numel() for w in model.parameters())
        if params != 1258:
            raise ValueError("Unexpected parameter count")
        optim = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, EXP["STEPS"] - 1, eta_min=.0001)
        for step, indices in enumerate(batch):
            optim.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(x[indices], hand[indices]), expected)
            loss.backward()
            optim.step()
            if step + 1 < EXP["STEPS"]:
                schedule.step()
        outputs.append(model.eval())
        ledger.append({"seed": seed, "updates": len(batch), "object_slots": int(batch.size), "parameters": params,
                       "start_sha256": seen, "fit_sha256": EXP["digest"](model),
                       "batch_sha256": sha256(batch.astype("<i4").tobytes()).hexdigest()})
        print(f"Fitted shared seed {seed}", flush=True)
    counts = {"old": dict(Counter(row[2] for row in measured)), "added": dict(Counter(row[2] for row in extra))}
    return (outputs, mean, std), ledger, counts


def select(columns, y, author, ea_negative, mode):
    key_groups = [author == tag for tag in ("CD9E", "710B")]
    use = author != "" if mode == "author" else np.ones(len(y), dtype=bool)
    values = {k: v[use] for k, v in columns.items()}
    out = {}
    for name, features, op, cuts, decisions in BASE["rule_family"](values):
        if op == "and":
            continue
        masks = [item[use] for item in key_groups]
        (a, c), (b, d) = [BASE["counts"](decisions[..., mask], y[use][mask]) for mask in masks]
        planned, negative = (a, b), (c, d)
        _, e = BASE["counts"](decisions[..., ea_negative[use]], y[use][ea_negative[use]])
        limits = [int((g & ~y).sum() // 20) for g in key_groups]
        limit_ea = int(ea_negative.sum() // 20)
        valid = (c <= limits[0]) & (d <= limits[1])
        if mode == "iw3_only":
            valid = (e <= limit_ea)
        elif mode == "author_and_iw3":
            valid &= e <= limit_ea
        sum_ship = a+b
        min_recall = np.minimum(a*int((key_groups[1] & y).sum()), b*int((key_groups[0] & y).sum()))
        fp = c+d+e
        entries = [tuple(map(int, i)) for i in np.argwhere(valid)]
        winner = max(entries, key=lambda i: (sum_ship[i], min_recall[i], -fp[i], sum(i), *i))
        serialized = [BASE["serialize_cut"](values[i]) for values, i in zip(cuts, winner, strict=True)]
        native_ea = np.ones(int(ea_negative.sum()), dtype=bool)
        native_masks = [columns[k][ea_negative] > float(t) for k,t in zip(features, serialized, strict=True)]
        native = (native_masks[0] if op == "single" else native_masks[0] | native_masks[1]) & native_ea
        out[name] = {"features": features, "op": op, "cuts": serialized,
                     "decisions_examined": int(np.prod(valid.shape)), "budget_feasible_decisions": int(valid.sum()),
                     "author_val": {k: {"tp": int(p[winner]), "fp": int(n[winner]), "fp_budget": lim}
                                    for k,p,n,lim in zip(("CD9E","710B"), planned, negative, limits, strict=True)},
                     "ea99_iw3_nonships": {"fp": int(native.sum()), "budget": limit_ea, "total": len(native)}}
    return out


def calibration_outputs(val, ea, model):
    all_rows = val + ea
    scores = BASE["score"](all_rows, model)
    roles = np.array([r[2] == 1 for r in all_rows])
    groups = np.array([r[0][-4:] if i < len(val) else "" for i, r in enumerate(all_rows)])
    ea_negative = groups == ""
    pure = {k: scores[k] for k in (CNN, CONCENTRATION)}
    family = BASE["rule_family"].__globals__
    names, pairs = family["NAMES"], family["PAIRS"]
    try:
        family["NAMES"] = (CNN, CONCENTRATION)
        family["PAIRS"] = ((CNN, CONCENTRATION),)
        return {mode: select(pure, roles, groups, ea_negative, mode) for mode in TREATMENTS}
    finally:
        family["NAMES"], family["PAIRS"] = names, pairs


def decisions(columns, rule):
    z = [columns[k] > float(t) for k,t in zip(rule["features"], rule["cuts"], strict=True)]
    return z[0] if rule["op"] == "single" else (z[0] | z[1])


def evaluate(rows, model, locks):
    columns = BASE["score"](rows, model)
    scope = np.array([r[1] == "3" for r in rows])
    targets = np.array([r[2] == 1 for r in rows])
    out = {}
    for mode, rules in locks.items():
        out[mode] = {}
        for rule, specification in rules.items():
            reference = decisions(columns, locks["author"][rule])
            changed = decisions(columns, specification)
            decision = np.where(scope, changed, reference)
            out[mode][rule] = {key: {"outcome": BASE["tally"](targets[mask], decision[mask]),
                                     "change_against_author": GEO["changes"](targets[mask], reference[mask], decision[mask])}
                               for key,mask in (("all", np.ones(len(scope), dtype=bool)), ("IW3", scope))}
    return out


def run(project, data, output):
    validation = GEO["val_labels"](project)
    geo = GEO["spatial"](project, validation)
    intake = REGISTRY["cohort"](project, data)
    records, geography = partition(project, intake, validation)
    model, ledger, fit = learn(records["fit_original"], records["fit_additional"])
    reference = GEO["calibration_rows"].__globals__["REFERENCE"]
    previous = reference["feature_sets"]
    try:
        reference["feature_sets"] = BASE["features"]
        val = GEO["calibration_rows"](project, validation)
    finally:
        reference["feature_sets"] = previous
    ea = [r.features(BASE["features"]) for r in records["cal"].values() if r.swath == "3" and r.role == 0]
    locks = calibration_outputs(val, ea, model)
    bounds = {str(n): -math.expm1(math.log(.05)/n) for n in [15, 59, len(ea), 96]}
    record = {"source_training_counts": fit, "fit": ledger, "geographic_checks": geography,
              "parent_validation_and_held_checks": geo, "locks": locks, "old_author_val": {"ships": 87, "nonships": 111, "iw3_nonships": 0},
              "iid_zero_fp_upper_95": bounds, "protocol_sha256": sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()}
    signature = BASE["dump"](output/"calibration.json", record)
    print(f"Three calibration conditions locked: {signature}", flush=True)
    held = {}
    for tag in sorted(GEO["HOLD"]):
        keys = [r for r in records["held"] if r.product.endswith(tag) and r.both_centers_observed]
        held[tag] = {str(center): evaluate([r.features(BASE["features"], center) for r in keys], model, locks)
                     for center in (0,1)}
    return BASE["dump"](output/"receipt.json", {"calibration_sha256": signature, "held": held,
                        "object_scores_written": 0, "network_bytes": 0, "formal_scoreable_water_km2": 0})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(f"Results: {run(args.project, args.data, args.output)}", flush=True)
