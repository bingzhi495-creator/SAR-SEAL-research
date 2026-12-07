"""Freeze a held-geography comparison of monotone pair rules and their oracle frontiers."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
EXP = runpy.run_path(str(PUBLIC / "opensar_iw3_exposure_weighting/study.py"))
ANALYTIC = runpy.run_path(str(PUBLIC / "opensar_range_doppler_dependence_readout/study.py"))
GEO = EXP["GEO"]
NAMES = ("equal_object_cnn", "concentration", "brightness")
PAIRS = tuple(combinations(NAMES, 2))
FALSE_BUDGETS = (0, 1, 3)
PARENT_SHA = "b459a1365b3697f6beb1d7778313db46622691dfd40d8390dba8698b3edd5f48"
ANALYTIC_SHA = "589307028fc6689508fb5f645f22f4a5489f914a6cb066556c10737ab633bb3a"


def read_lock(name, digest):
    raw = (PUBLIC / name / "calibration.json").read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"The pinned calibration changed: {name}")
    return json.loads(raw)


def features(signal, rate):
    a = ANALYTIC["measure"](signal, rate)
    b = EXP["callback"](signal, rate)
    return {**b, "concentration": a["factorized_concentration"], "brightness_scalar": a["old_brightness"]}


def model_state(records, lock):
    hold = GEO["HOLD"]
    old = [x.features(EXP["callback"]) for x in records.original if x.product[-4:] not in hold]
    new = [x.features(EXP["callback"]) for x in records.added if x.product[-4:] not in hold]
    if Counter(x[2] for x in old) != {1: 190, 0: 79} or len(new) != 71:
        raise ValueError("Pinned CNN fit inputs changed")
    manual = np.stack([r[3]["zero"] for r in old])
    mean, deviation = manual.mean(axis=0), manual.std(axis=0)
    deviation[deviation < 1e-8] = 1.0
    x, hand = EXP["tensors"](old + new, mean, deviation)
    target = torch.tensor([1.0] * 16 + [0.0] * 16)
    models, hashes = [], []
    for seed, recorded in zip(EXP["SEEDS"], lock["training"]["equal_object"], strict=True):
        indices = EXP["exposure_plans"](old, new, seed)["equal_object"]
        batch_hash = sha256(indices.astype("<i4").tobytes()).hexdigest()
        torch.manual_seed(seed)
        model = EXP["MODEL"]["SpectrumHead"](True)
        start = EXP["digest"](model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EXP["STEPS"] - 1, eta_min=.0001)
        for step, batch in enumerate(indices):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(x[batch], hand[batch]), target)
            loss.backward()
            optimizer.step()
            if step + 1 < EXP["STEPS"]:
                schedule.step()
        finish = EXP["digest"](model)
        if (seed, start, finish, batch_hash) != (recorded["seed"], recorded["start_sha256"], recorded["fit_sha256"],
                                                recorded["batch_index_sha256"]):
            raise ValueError("Equal-object CNN does not exactly reproduce the pinned original fit")
        models.append(model.eval())
        hashes.append(finish)
        print(f"Verified original equal-object CNN seed {seed}", flush=True)
    return (models, mean, deviation), hashes


def score(rows, state):
    models, mean, deviation = state
    x, hand = EXP["tensors"](rows, mean, deviation)
    with torch.inference_mode():
        cnn = np.mean([m(x, hand).numpy().astype(np.float64) for m in models], axis=0)
    return {NAMES[0]: cnn, NAMES[1]: np.array([r[3]["concentration"] for r in rows]),
            NAMES[2]: np.array([r[3]["brightness_scalar"] for r in rows])}


def grid(x):
    if not np.isfinite(x).all():
        raise ValueError("Threshold grids require finite scores")
    return np.r_[-np.inf, np.unique(x), np.inf]


def rule_family(columns):
    single = [(name, (name,), "single") for name in NAMES]
    pairs = [(f"{a}__{b}__{op}", (a, b), op) for a, b in PAIRS for op in ("and", "or")]
    for name, features, kind in single + pairs:
        cuts = [grid(columns[key]) for key in features]
        truth = [(columns[k][None, :] > t[:, None]) for k, t in zip(features, cuts, strict=True)]
        if len(features) == 1:
            outcomes = truth[0]
        elif kind == "and":
            outcomes = truth[0][:, None, :] & truth[1][None, :, :]
        else:
            outcomes = truth[0][:, None, :] | truth[1][None, :, :]
        yield name, features, kind, cuts, outcomes


def counts(outcomes, y):
    return outcomes[..., y].sum(axis=-1), outcomes[..., ~y].sum(axis=-1)


def serialize_cut(value):
    return "-inf" if value == -np.inf else "+inf" if value == np.inf else float(value)


def lock_on_val(columns, y, mother):
    a, b = (mother == tag for tag in ("CD9E", "710B"))
    locked = {}
    for name, features, kind, cuts, outcomes in rule_family(columns):
        ap, an = counts(outcomes[..., a], y[a]); bp, bn = counts(outcomes[..., b], y[b])
        feasible = (an <= sum(~y[a]) // 20) & (bn <= sum(~y[b]) // 20)
        # Compare minimum recalls exactly using their common product denominator.
        min_recall_numerator = np.minimum(ap * sum(y[b]), bp * sum(y[a]))
        indices = [tuple(map(int, i)) for i in np.argwhere(feasible)]
        def key(i):
            return ap[i] + bp[i], min_recall_numerator[i], -an[i] - bn[i], sum(i), *i
        best = max(indices, key=key)
        cut = tuple(serialize_cut(c[i]) for c, i in zip(cuts, best, strict=True))
        locked[name] = {"features": features, "op": kind, "cuts": cut,
                        "feasible_threshold_tuples": len(indices), "calibration": {
                            "CD9E": {"tp": int(ap[best]), "fp": int(an[best])}, "710B": {"tp": int(bp[best]), "fp": int(bn[best])}}}
    return locked


def tally(y, selected):
    return {"ships": int(y.sum()), "explicit_nonships": int((~y).sum()),
            "tp": int(np.sum(y & selected)), "fp": int(np.sum(~y & selected))}


def report_lock(columns, y, rules, original):
    report = {}
    for name, settings in rules.items():
        masks = [columns[f] > float(t) for f, t in zip(settings["features"], settings["cuts"], strict=True)]
        mode = settings["op"]
        selected = masks[0] if mode == "single" else masks[0] & masks[1] if mode == "and" else masks[0] | masks[1]
        report[name] = tally(y, selected)
    return {"val_selected": report, "original_single_thresholds": {
        name: tally(y, columns[name] >= value) for name, value in original.items()}}


def zero_union(x, z, y):
    p0, p1, n0, n1 = x[y], z[y], x[~y], z[~y]
    dominated = ((n0[:, None] >= p0[None, :]) & (n1[:, None] >= p1[None, :])).any(axis=0)
    return int((~dominated).sum())


def oracle(columns, y):
    out = {}
    for name, _, _, _, outcomes in rule_family(columns):
        tp, fp = counts(outcomes, y)
        need = (4 * int(y.sum()) + 4) // 5
        out[name] = {"max_tp_by_exact_fp_budget": {str(b): int(tp[fp <= b].max()) for b in FALSE_BUDGETS},
                     "minimum_fp_at_recall80": int(fp[tp >= need].min())}
    union = {f"{a}__{b}": zero_union(columns[a], columns[b], y) for a, b in PAIRS}
    return {"threshold_family": out, "arbitrary_coordinate_monotone_zero_fp_max_tp": union}


def synthetic_check():
    rng = np.random.default_rng(52771)
    checked = 0
    for _ in range(128):
        x, z = rng.integers(0, 5, size=(2, 7))
        y = np.r_[True, True, True, False, False, False, False]
        closes = (x[None, :] >= x[:, None]) & (z[None, :] >= z[:, None])
        brute = 0
        for subset in range(1 << len(y)):
            accepted = ((subset >> np.arange(len(y))) & 1).astype(bool)
            if not (accepted & ~y).any() and not (closes & accepted[:, None] & ~accepted[None, :]).any():
                brute = max(brute, int((accepted & y).sum()))
        if zero_union(x, z, y) != brute:
            raise ValueError("Tied exhaustive monotone-set check disagreed")
        checked += 1
    return checked


def dump(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def run(project, data, destination):
    parent = read_lock("opensar_iw3_exposure_weighting", PARENT_SHA)
    analytic = read_lock("opensar_range_doppler_dependence_readout", ANALYTIC_SHA)
    intake = GEO["INTAKE"]["cohort"](project, data)
    state, model_hashes = model_state(intake, parent)
    labels = GEO["val_labels"](project)
    geo = GEO["spatial"](project, labels)
    reference = GEO["calibration_rows"].__globals__["REFERENCE"]
    prior_features = reference["feature_sets"]
    try:
        reference["feature_sets"] = features
        val = GEO["calibration_rows"](project, labels)
    finally:
        reference["feature_sets"] = prior_features
    columns = score(val, state)
    y = np.array([r[2] == 1 for r in val])
    mother = np.array([r[0][-4:] for r in val])
    original = {NAMES[0]: parent["thresholds"]["equal_object"]["thresholds"]["5"],
                NAMES[1]: analytic["thresholds"]["factorized_concentration"]["5"],
                NAMES[2]: analytic["thresholds"]["old_brightness"]["5"]}
    rules = lock_on_val(columns, y, mother)
    calibration = dump(destination / "calibration.json", {"rules": rules, "original_5pct_single_cut": original,
                       "parent_calibration_sha256": PARENT_SHA, "analytic_calibration_sha256": ANALYTIC_SHA,
                       "same_original_cnn_parameter_sha256": model_hashes, "spatial_checks": geo,
                       "protocol_sha256": sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()})
    print(f"Author VAL threshold artifact secured: {calibration}", flush=True)
    held = {}
    for m in sorted(GEO["HOLD"]):
        recs = [r for r in intake.original + intake.added if r.product.endswith(m) and r.both_centers_observed]
        held[m] = {}
        for center in (0, 1):
            rows = [rec.features(features, center) for rec in recs]
            measured = score(rows, state)
            held[m][str(center)] = {}
            for swath in ("all", "IW3"):
                include = np.array([swath == "all" or r[1] == "3" for r in rows])
                y = np.array([row[2] == 1 for row in rows])[include]
                views = {name: vals[include] for name, vals in measured.items()}
                held[m][str(center)][swath] = {"fixed": report_lock(views, y, rules, original), "retrospective": oracle(views, y)}
    dump(destination / "receipt.json", {"calibration_sha256": calibration, "held": held,
         "synthetic_monotone_set_checks": synthetic_check(), "fit_parameter_changes_vs_original_cnn": 0,
         "net_new_scientific_reads": 0, "test_archive_accessed": False, "formal_scored_water_km2": 0})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.project, args.data, args.output)
