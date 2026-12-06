"""Test a 30-round distillation-weight ramp at the same 300-round RD budget."""

import argparse
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from math import ceil
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "native_rd_range_feature_distillation"
sys.path.insert(0, str(REFERENCE))
import feature

length = feature.length
ARMS = (feature.ALIGNED, feature.SHUFFLED)
GUARD = length.GUARD
WARMUP = 30
RECEIPTS = ("lock.json", "results.json")


def ramp(fit_count, steps):
    boundaries = [ceil(epoch * fit_count / length.BATCH) for epoch in range(1, WARMUP)]
    return tuple(feature.FEATURE_WEIGHT * (1 + bisect_left(boundaries, step)) / WARMUP
                 for step in range(1, steps + 1))


def fit_student(fit, roles, query, batches, seed, targets):
    torch.manual_seed(seed)
    model = length.CompactCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=len(batches) - 1, eta_min=.00002)
    hard = torch.as_tensor(roles, dtype=torch.float32)
    for step, (batch, weight) in enumerate(zip(batches, ramp(len(roles), len(batches)), strict=True), start=1):
        optimizer.zero_grad(set_to_none=True)
        activation, logits = feature.map_and_score(model, fit[batch])
        distance = 1. - (feature.range_description(activation) * targets[batch]).sum(dim=1)
        loss = F.binary_cross_entropy_with_logits(logits, hard[batch]) + weight * distance.mean()
        loss.backward()
        optimizer.step()
        if step < len(batches):
            scheduler.step()
    return length.predict(model.eval(), query)


def fit_predict(cohort, total, days, fit_ids, query_ids):
    with zipfile.ZipFile(cohort) as data:
        roles = length.read_prefix(data, "y", total_n=total, take_n=len(days),
                                   tail_shape=(), dtype=np.dtype("<i4"))[fit_ids]
        rd = length.load_power(data, "rd", total, max(len(days), int(max(query_ids)) + 1))
        focused = length.load_power(data, "focused", total, len(days))[fit_ids]
    fit, query = rd[fit_ids], rd[query_ids]
    n = len(roles)
    updates = length.exposures(n)[1]
    scores = {name: [] for name in (*ARMS, GUARD)}
    guard = length.guard_scores(query.numpy()[:, 0])[1]
    for seed in length.SEEDS:
        batches = length.shared_batches(roles, seed, updates)
        teacher = length.fit_view(focused, roles, batches[:length.STEPS], seed)
        with torch.no_grad():
            targets = feature.range_description(teacher.layers(focused))
        order = length.shuffled_indices(days[fit_ids], roles, seed=seed)
        for name, target in zip(ARMS, (targets, targets[order]), strict=True):
            scores[name].append(fit_student(fit, roles, query, batches, seed, target))
        scores[GUARD].append(guard)
    return {name: np.asarray(rows) for name, rows in scores.items()}, dict(
        fit_objects=n, updates_per_seed_per_arm=updates,
        slots_per_seed_per_arm=updates * length.BATCH,
        first_full_weight_update=ceil(29 * n / length.BATCH) + 1,
    )


def validation_fold(cohort, total, days, excluded):
    query = np.flatnonzero(days == excluded)
    scores, receipt = fit_predict(cohort, total, days, np.flatnonzero(days != excluded), query)
    return str(excluded), query, scores, receipt


def run(cohort, work, workers):
    meta, n_fit = length.cohort_metadata(cohort)
    days = meta["day"][:n_fit]
    total = len(meta["day"])
    with zipfile.ZipFile(cohort) as data:
        roles = length.read_prefix(data, "y", total_n=total, take_n=n_fit,
                                   tail_shape=(), dtype=np.dtype("<i4"))
    length.require_parent_counts(roles, days, length.FIT, (93, 44))
    oof, folds = {}, {}
    with ProcessPoolExecutor(max_workers=workers, initializer=length.configure_torch) as pool:
        jobs = [pool.submit(validation_fold, cohort, total, days, day) for day in np.unique(days)]
        for job in jobs:
            day, query, scores, receipt = job.result()
            folds[day] = receipt
            for name, rows in scores.items():
                oof.setdefault(name, np.full((len(length.SEEDS), n_fit), np.nan))[:, query] = rows
            print(f"Calibration fold {day}: {folds[day]['updates_per_seed_per_arm']} updates/arm/seed", flush=True)
    rules = {}
    for name, scores in oof.items():
        if not np.isfinite(scores).all():
            raise ValueError(f"Incomplete calibration values: {name}")
        mean = scores.mean(axis=0)
        threshold, point = length.best_at_recall(roles, mean, length.minimum_ship_hits(int(roles.sum())))
        rules[name] = dict(threshold=threshold, fit_fold_out_point=point,
                           oof_balanced_log_loss=None if name == GUARD else length.balanced_loss(roles, mean))
    previous_lock = feature.read_json(REFERENCE / "lock.json")
    if rules[GUARD] != previous_lock["rules"][GUARD]:
        raise ValueError("Existing guard-band calibration changed")
    lock = work / "lock.json"
    length.write_json(lock, dict(
        protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        fixed_control_lock_sha256=sha256((REFERENCE / "lock.json").read_bytes()).hexdigest(),
        folds=folds, rules=rules, seeds=length.SEEDS, batch=length.BATCH,
        teacher_updates=length.STEPS, warmup_rounds=WARMUP,
        feature_weight=feature.FEATURE_WEIGHT, formal_confirmation_scored=False,
    ))
    print("Calibration thresholds locked before reading held labels.", flush=True)
    held = meta["split"] == "held"
    scores, full = fit_predict(cohort, total, days, np.arange(n_fit), np.flatnonzero(held))
    with np.load(cohort, allow_pickle=False) as data:
        actual = data["y"][held]
    held_days, iw = meta["day"][held], meta["iw"][held]
    length.require_parent_counts(actual, held_days, length.HELD, (119, 37))
    results = {name: length.checkpoint(actual, values, held_days, iw, rules[name]["threshold"])
               for name, values in scores.items()}
    previous_result = feature.read_json(REFERENCE / "results.json")
    if results[GUARD] != previous_result["held"][GUARD]:
        raise ValueError("Existing guard-band evaluation changed")
    length.write_json(work / "results.json", dict(
        lock_sha256=sha256(lock.read_bytes()).hexdigest(), full_fit=full, warmup=results,
        fixed={name: previous_result["held"][name] for name in ARMS},
        fixed_control_result_sha256=sha256((REFERENCE / "results.json").read_bytes()).hexdigest(),
        formal_confirmation_scored=False,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=(1, 2, 3, 4))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any((HERE / name).exists() != args.verify for name in RECEIPTS):
        raise FileExistsError("Check whether the experiment receipts already exist")
    length.configure_torch()
    with TemporaryDirectory(prefix="rd_warmup_", dir=args.data) as temp:
        work = Path(temp)
        cohort = work / "cohort.npz"
        length.materialize_scratch(args.project, args.data, cohort)
        started = perf_counter()
        run(cohort, work, args.workers)
        elapsed = round(perf_counter() - started, 3)
        if args.verify:
            if any((HERE / name).read_bytes() != (work / name).read_bytes() for name in RECEIPTS):
                raise ValueError("Independent replay changed an aggregate")
            length.write_json(HERE / "verification.json", dict(
                byte_exact={name: sha256((work / name).read_bytes()).hexdigest() for name in RECEIPTS},
                formal_confirmation_scored=False))
        else:
            for name in RECEIPTS:
                (work / name).replace(HERE / name)
            length.write_json(HERE / "runtime.json", dict(
                fit_calibration_and_scoring_seconds=elapsed, workers=args.workers,
                device="local CPU", cohort_materialization_excluded=True))
    print(f"Completed after {elapsed} seconds.", flush=True)


if __name__ == "__main__":
    main()
