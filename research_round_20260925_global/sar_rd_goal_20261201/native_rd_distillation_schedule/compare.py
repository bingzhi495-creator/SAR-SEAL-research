"""Matched 300-exposure student schedules with a fixed RD guard fusion."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "native_rd_distillation_length"
sys.path.insert(0, str(PRIOR))
import length

FIXED = "300_exposures"
COSINE = length.COSINE_SCHEDULE
GUARD = length.GUARD
FUSION_WEIGHT = 0.25


def score_scale(scores):
    q1, median, q3 = np.quantile(scores.mean(axis=0), [.25, .5, .75])
    return [float(median), max(float(q3 - q1), .125)]


def hybrid(scores, scales):
    med, spread = scales[GUARD]
    guard = (scores[GUARD] - med) / spread
    out = {}
    for name, (med, spread) in scales.items():
        if name.endswith("/" + COSINE):
            out[name + "/guard_residual"] = guard + FUSION_WEIGHT * np.tanh((scores[name] - med) / spread)
    return out


def fold_job(path, days, total, excluded):
    use = np.flatnonzero(days != excluded)
    query = np.flatnonzero(days == excluded)
    start = perf_counter()
    scores, details = length.fold(path, total, days, use, query, contrast=True)
    return str(excluded), query, scores, details, perf_counter() - start


def run(path, output, workers, save_runtime):
    started = perf_counter()
    meta, n_fit = length.cohort_metadata(path)
    days = meta["day"][:n_fit]
    total = len(meta["day"])
    with zipfile.ZipFile(path) as archive:
        y = length.read_prefix(archive, "y", total_n=total, take_n=n_fit,
                               tail_shape=(), dtype=np.dtype("<i4"))
    length.require_parent_counts(y, days, length.FIT, (93, 44))
    lock_reference = json.loads((PRIOR / "lock.json").read_bytes())
    result_reference = json.loads((PRIOR / "results.json").read_bytes())
    oof, details, run_times = {}, {}, {}
    with ProcessPoolExecutor(max_workers=workers, initializer=length.configure_torch) as workers_pool:
        jobs = [workers_pool.submit(fold_job, path, days, total, day) for day in np.unique(days)]
        for job in as_completed(jobs):
            day, indices, scores, receipt, elapsed = job.result()
            for name, score in scores.items():
                oof.setdefault(name, np.full((len(length.SEEDS), n_fit), np.nan))[:, indices] = score
            details[day] = receipt
            run_times[day] = round(elapsed, 3)
            print("OOF complete", day, receipt["updates"], flush=True)
    if any(not np.isfinite(value).all() for value in oof.values()):
        raise ValueError("Incomplete fitting-group predictions")
    scale = {name: score_scale(value) for name, value in oof.items() if name == GUARD
             or name.endswith("/" + COSINE)}
    oof.update(hybrid(oof, scale))
    rules = {}
    for name, score in oof.items():
        mean = score.mean(axis=0)
        threshold, snapshot = length.best_at_recall(y, mean, length.minimum_ship_hits(int(y.sum())))
        loss = length.balanced_loss(y, mean) if name != GUARD and not name.endswith("guard_residual") else None
        rule = dict(threshold=threshold, fit_fold_out_point=snapshot, oof_balanced_log_loss=loss)
        if name == GUARD or name.endswith("/" + FIXED):
            if rule != lock_reference["rules"][name]:
                raise ValueError(f"Historical locked rule changed for {name}")
        rules[name] = rule
    lock_path = output / "lock.json"
    length.write_json(lock_path, dict(
        protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        initial_learning_rate=.002, cosine_last_update_learning_rate=.00002,
        batch=length.BATCH, seeds=length.SEEDS, teacher_updates=length.STEPS,
        fit_groups=dict(sorted(details.items())), hybrid_calibration=scale, hybrid_weight=FUSION_WEIGHT,
        rules=rules, held_identity_scored_after_lock=True, formal_confirmation_scored=False,
    ))
    print("Training-group operating points locked.", flush=True)

    held = meta["split"] == "held"
    full_start = perf_counter()
    scores, full = length.fold(path, total, days, np.arange(n_fit), np.flatnonzero(held), contrast=True)
    full_seconds = round(perf_counter() - full_start, 3)
    scores.update(hybrid(scores, scale))
    with np.load(path, allow_pickle=False) as archive:
        actual = archive["y"][held]
    held_days, held_iw = meta["day"][held], meta["iw"][held]
    length.require_parent_counts(actual, held_days, length.HELD, (119, 37))
    result = {name: length.checkpoint(actual, score, held_days, held_iw, rules[name]["threshold"])
              for name, score in scores.items()}
    for name, row in result.items():
        if name == GUARD or name.endswith("/" + FIXED):
            if row != result_reference["held"][name]:
                raise ValueError(f"Historical held-group result changed for {name}")
    length.write_json(output / "results.json", dict(
        lock_sha256=sha256(lock_path.read_bytes()).hexdigest(), full_fit=full, held=result,
        historical_300_and_guard_exact=True, formal_confirmation_scored=False,
    ))
    if save_runtime:
        length.write_json(output / "runtime.json", dict(
            fit_fold_seconds=dict(sorted(run_times.items())), full_fit_seconds=full_seconds,
            analysis_wall_seconds=round(perf_counter() - started, 3), device="local CPU", workers=workers,
            training_and_inference_included=True, cohort_materialization_excluded=True,
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=3)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    length.configure_torch()
    if not args.verify and (HERE / "lock.json").exists():
        raise FileExistsError("A locked schedule receipt already exists")
    with TemporaryDirectory(prefix="rd_schedule_ephemeral_", dir=args.data) as tmp:
        path = Path(tmp)
        cohort = path / "cohort.npz"
        length.materialize_scratch(args.project, args.data, cohort)
        run(cohort, path, args.workers, not args.verify)
        names = ("lock.json", "results.json")
        if args.verify:
            receipts = {}
            for name in names:
                payload = (path / name).read_bytes()
                if payload != (HERE / name).read_bytes():
                    raise ValueError(f"Byte replay mismatch in {name}")
                receipts[name] = sha256(payload).hexdigest()
            length.write_json(HERE / "verification.json", dict(byte_exact=receipts, formal_confirmation_scored=False))
        else:
            for name in (*names, "runtime.json"):
                (path / name).replace(HERE / name)
    print("Schedule comparison complete.", flush=True)


if __name__ == "__main__":
    main()
