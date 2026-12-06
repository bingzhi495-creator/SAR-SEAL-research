"""Isolate slant-range ordering in same-event SAR-to-RD feature supervision."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import permutations
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "native_rd_range_feature_distillation"
sys.path.insert(0, str(PRIOR))
import feature as previous

length = previous.length
ALIGNED = previous.ALIGNED
GUARD = length.GUARD
SHUFFLED_ORDER = "rd_same_event_permuted_range"
POOLED = "rd_same_event_mean_range"
ARMS = (ALIGNED, SHUFFLED_ORDER, POOLED)
PERMUTATION_SEED = 891205
RANGE_BINS = 4
NONIDENTITY = tuple(order for order in permutations(range(RANGE_BINS))
                    if order != tuple(range(RANGE_BINS)))
FUSION_WEIGHT = .25


def order_controls(description, ids):
    """Use one stable nonidentity order for each entire teacher descriptor."""
    weights = description.reshape(len(ids), -1, RANGE_BINS)
    rngs = [np.random.default_rng(np.random.SeedSequence([PERMUTATION_SEED, int(i)]))
            for i in ids]
    orders = torch.as_tensor([NONIDENTITY[rng.integers(len(NONIDENTITY))] for rng in rngs],
                            device=description.device)
    scrambled = weights.gather(2, orders[:, None, :].expand_as(weights))
    pooled = weights.mean(dim=2, keepdim=True).expand_as(weights)
    return scrambled.flatten(1), F.normalize(pooled.reshape(len(ids), -1), dim=1)


def training_budget(fit_count, rounds):
    index = {300: 1, 500: 2}[rounds]
    updates = length.exposures(fit_count)[index]
    return dict(fit_count=fit_count, updates_per_seed_per_arm=updates,
                slots_per_seed_per_arm=updates * length.BATCH)


def fit_predict(path, total, days, fit_ids, query_ids, rounds=300):
    fit_total = len(days)
    with zipfile.ZipFile(path) as archive:
        roles = length.read_prefix(archive, "y", total_n=total, take_n=fit_total,
                                   tail_shape=(), dtype=np.dtype("<i4"))[fit_ids]
        rd = length.load_power(archive, "rd", total, max(fit_total, int(max(query_ids)) + 1))
        focused = length.load_power(archive, "focused", total, fit_total)[fit_ids]
    fit, query = rd[fit_ids], rd[query_ids]
    receipt = training_budget(len(fit_ids), rounds)
    updates = receipt["updates_per_seed_per_arm"]
    output = {name: [] for name in ARMS}
    for seed in length.SEEDS:
        batches = length.shared_batches(roles, seed, updates)
        teacher = length.fit_view(focused, roles, batches[:length.STEPS], seed)
        with torch.no_grad():
            correct = previous.range_description(teacher.layers(focused))
            permuted, pooled = order_controls(correct, fit_ids)
        for name, target in zip(ARMS, (correct, permuted, pooled), strict=True):
            score = previous.fit_feature_student(fit, roles, query, batches, seed, target)
            output[name].append(score)
    scores = {name: np.asarray(value) for name, value in output.items()}
    guard = length.guard_scores(query.numpy()[:, 0])[1]
    scores[GUARD] = np.broadcast_to(guard, (len(length.SEEDS), len(query_ids)))
    return scores, receipt


def by_date(path, total, days, excluded, rounds=300):
    query = np.flatnonzero(days == excluded)
    scores, receipt = fit_predict(path, total, days, np.flatnonzero(days != excluded), query, rounds)
    return str(excluded), query, scores, receipt


def window_scales(scores):
    scales = {}
    for name, value in scores.items():
        q1, med, q3 = np.quantile(value.mean(axis=0), [.25, .5, .75])
        scales[name] = [float(med), max(float(q3 - q1), .125)]
    return scales


def add_guard_residual(scores, scales):
    gm, gs = scales[GUARD]
    guard = (scores[GUARD] - gm) / gs
    for name in ARMS:
        median, spread = scales[name]
        scores[f"{name}/guard_residual"] = guard + FUSION_WEIGHT * np.tanh(
            (scores[name] - median) / spread)


def same_controls(value, reference, rounds):
    controls = (ALIGNED, GUARD) if rounds == 300 else (GUARD,)
    for name in controls:
        if value[name] != reference[name]:
            raise ValueError(f"Prior same-budget control changed: {name}")


def run(cohort, work, workers, rounds=300, protocol=None, provenance=None):
    if protocol is None:
        protocol = HERE / "PROTOCOL_ZH.md"
    meta, n_fit = length.cohort_metadata(cohort)
    days = meta["day"][:n_fit]
    total = len(meta["day"])
    with zipfile.ZipFile(cohort) as archive:
        roles = length.read_prefix(archive, "y", total_n=total, take_n=n_fit,
                                   tail_shape=(), dtype=np.dtype("<i4"))
    length.require_parent_counts(roles, days, length.FIT, (93, 44))
    oof, folds = {}, {}
    with ProcessPoolExecutor(max_workers=workers, initializer=length.configure_torch) as pool:
        jobs = [pool.submit(by_date, cohort, total, days, day, rounds) for day in np.unique(days)]
        for job in jobs:
            day, query, scores, facts = job.result()
            for name, values in scores.items():
                oof.setdefault(name, np.full((len(length.SEEDS), n_fit), np.nan))[:, query] = values
            folds[day] = facts
            print(f"Fitting fold {day} completed: {facts['updates_per_seed_per_arm']} updates/arm/seed",
                  flush=True)
    if any(not np.isfinite(values).all() for values in oof.values()):
        raise ValueError("Incomplete early scores")
    scales = window_scales(oof)
    add_guard_residual(oof, scales)
    rules = {}
    for name, values in oof.items():
        mean = values.mean(axis=0)
        threshold, point = length.best_at_recall(roles, mean, length.minimum_ship_hits(int(roles.sum())))
        loss = None if name == GUARD or name.endswith("/guard_residual") else length.balanced_loss(roles, mean)
        rules[name] = dict(threshold=threshold, fit_fold_out_point=point, oof_balanced_log_loss=loss)
    same_controls(rules, previous.read_json(PRIOR / "lock.json")["rules"], rounds)
    lock = work / "lock.json"
    ledger = dict(protocol_sha256=sha256(protocol.read_bytes()).hexdigest(),
                                 folds=folds, rules=rules, scales=scales, fusion_weight=FUSION_WEIGHT,
                                 seed_order=length.SEEDS, batch=length.BATCH, teacher_updates=length.STEPS,
                                 permutation_seed=PERMUTATION_SEED, formal_confirmation_scored=False)
    if provenance is not None:
        ledger["training_provenance"] = provenance
    length.write_json(lock, ledger)
    print("All fitting-acquisition thresholds locked.", flush=True)
    held = meta["split"] == "held"
    scores, receipt = fit_predict(cohort, total, days, np.arange(n_fit), np.flatnonzero(held), rounds)
    add_guard_residual(scores, scales)
    with np.load(cohort, allow_pickle=False) as archive:
        actual = archive["y"][held]
    held_days, iw = meta["day"][held], meta["iw"][held]
    length.require_parent_counts(actual, held_days, length.HELD, (119, 37))
    result = {name: length.checkpoint(actual, value, held_days, iw, rules[name]["threshold"])
              for name, value in scores.items()}
    same_controls(result, previous.read_json(PRIOR / "results.json")["held"], rounds)
    length.write_json(work / "results.json", dict(lock_sha256=sha256(lock.read_bytes()).hexdigest(),
                                                 full_fit=receipt, held=result,
                                                 reproduced_existing_controls=True,
                                                 formal_confirmation_scored=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=(1, 2, 3, 4))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    files = ("lock.json", "results.json")
    if any((HERE / name).exists() != args.verify for name in files):
        raise ValueError("Check whether the original receipts already exist")
    length.configure_torch()
    with TemporaryDirectory(prefix="rd_range_order_", dir=args.data) as tmp:
        work = Path(tmp)
        cohort = work / "cohort.npz"
        length.materialize_scratch(args.project, args.data, cohort)
        started = perf_counter()
        run(cohort, work, args.workers)
        elapsed = round(perf_counter() - started, 3)
        if args.verify:
            if any((HERE / name).read_bytes() != (work / name).read_bytes() for name in files):
                raise ValueError("Independent replay changed an aggregate")
            length.write_json(HERE / "verification.json", dict(
                byte_exact={name: sha256((work / name).read_bytes()).hexdigest() for name in files},
                formal_confirmation_scored=False))
        else:
            for name in files:
                (work / name).replace(HERE / name)
            length.write_json(HERE / "runtime.json", dict(
                fit_calibration_and_scoring_seconds=elapsed, workers=args.workers,
                device="local CPU", cohort_materialization_excluded=True))
    print(f"Completed after {elapsed} s.", flush=True)


if __name__ == "__main__":
    main()
