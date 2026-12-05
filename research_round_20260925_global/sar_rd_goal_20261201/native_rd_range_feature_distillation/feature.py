"""Compare same-crop feature distillation with matched 300-round controls."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "native_rd_distillation_length"))
import length

ALIGNED = "rd_aligned_range_features"
SHUFFLED = "rd_shuffled_range_features"
REFERENCE = PUBLIC / "native_rd_distillation_schedule"
COSINE = length.COSINE_SCHEDULE
CONTROLS = {
    "rd_hard_labels": f"rd_cnn/{COSINE}",
    "rd_aligned_logits": f"rd_sar_teacher/{COSINE}",
    length.GUARD: length.GUARD,
}
FEATURE_WEIGHT = .25


def range_description(activation):
    """Pool view-specific coordinates while preserving the order of slant range."""
    mean = F.adaptive_avg_pool1d(activation.mean(dim=2), 4)
    peak = F.adaptive_max_pool1d(activation.amax(dim=2), 4)
    return F.normalize(torch.cat((mean, peak), dim=1).flatten(1), dim=1)


def map_and_score(model, power):
    activation = model.layers(power)
    mean = F.adaptive_avg_pool2d(activation, (2, 2))
    peak = F.adaptive_max_pool2d(activation, (2, 2))
    return activation, model.classifier(torch.cat((mean, peak), dim=1).flatten(1)).squeeze(1)


def fit_feature_student(fit, roles, query, batches, seed, targets):
    torch.manual_seed(seed)
    model = length.CompactCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=len(batches) - 1, eta_min=.00002,
    )
    hard = torch.as_tensor(roles, dtype=torch.float32)
    for step, batch in enumerate(batches, start=1):
        optimizer.zero_grad(set_to_none=True)
        activation, logits = map_and_score(model, fit[batch])
        distance = 1. - (range_description(activation) * targets[batch]).sum(dim=1)
        loss = F.binary_cross_entropy_with_logits(logits, hard[batch]) + FEATURE_WEIGHT * distance.mean()
        loss.backward()
        optimizer.step()
        if step < len(batches):
            scheduler.step()
    return length.predict(model.eval(), query)


def fit_and_predict(path, total, days, fit_ids, query_ids):
    n_fit = len(days)
    with zipfile.ZipFile(path) as archive:
        roles = length.read_prefix(archive, "y", total_n=total, take_n=n_fit,
                                   tail_shape=(), dtype=np.dtype("<i4"))[fit_ids]
        rd = length.load_power(archive, "rd", total, max(n_fit, int(max(query_ids)) + 1))
        focused = length.load_power(archive, "focused", total, n_fit)[fit_ids]
    fit, query = rd[fit_ids], rd[query_ids]
    updates = length.exposures(len(fit_ids))[1]
    scores = {name: [] for name in (*CONTROLS, ALIGNED, SHUFFLED)}
    guard = length.guard_scores(query.numpy()[:, 0])[1]
    shuffled_counts = []
    for seed in length.SEEDS:
        batches = length.shared_batches(roles, seed, updates)
        teacher = length.fit_view(focused, roles, batches[:length.STEPS], seed)
        teacher_logits = length.predict(teacher, focused)
        with torch.no_grad():
            description = range_description(teacher.layers(focused))
        shuffled = length.shuffled_indices(days[fit_ids], roles, seed=seed)
        shuffled_counts.append(int(np.count_nonzero(shuffled != np.arange(len(shuffled)))))
        for name, soft in (("rd_hard_labels", None), ("rd_aligned_logits", teacher_logits)):
            predictions, _ = length.trajectory(fit, roles, query, [updates], batches, seed, soft, cosine=True)
            scores[name].append(predictions[0])
        scores[ALIGNED].append(fit_feature_student(fit, roles, query, batches, seed, description))
        scores[SHUFFLED].append(fit_feature_student(fit, roles, query, batches, seed, description[shuffled]))
        scores[length.GUARD].append(guard)
    receipt = dict(fit_count=len(fit_ids), updates_per_seed_per_arm=updates,
                   slots_per_seed_per_arm=updates * length.BATCH, relocated_features_by_seed=shuffled_counts)
    return {name: np.asarray(value) for name, value in scores.items()}, receipt


def calibration_fold(path, total, days, excluded):
    query = np.flatnonzero(days == excluded)
    scores, receipt = fit_and_predict(path, total, days, np.flatnonzero(days != excluded), query)
    return str(excluded), query, scores, receipt


def read_json(path):
    return json.loads(path.read_bytes())


def assert_controls(rows, reference):
    for name, old in CONTROLS.items():
        if rows[name] != reference[old]:
            raise ValueError(f"matched 300-round control changed: {name}")


def run(cohort, output, workers):
    meta, n_fit = length.cohort_metadata(cohort)
    days = meta["day"][:n_fit]
    total = len(meta["day"])
    with zipfile.ZipFile(cohort) as archive:
        roles = length.read_prefix(archive, "y", total_n=total, take_n=n_fit,
                                   tail_shape=(), dtype=np.dtype("<i4"))
    length.require_parent_counts(roles, days, length.FIT, (93, 44))
    oof, folds = {}, {}
    with ProcessPoolExecutor(max_workers=workers, initializer=length.configure_torch) as pool:
        jobs = [pool.submit(calibration_fold, cohort, total, days, day) for day in np.unique(days)]
        for job in jobs:
            day, query, scores, receipt = job.result()
            for name, values in scores.items():
                oof.setdefault(name, np.full((len(length.SEEDS), n_fit), np.nan))[:, query] = values
            folds[day] = receipt
            print(f"Calibration fold {day}: {receipt['updates_per_seed_per_arm']} updates/arm/seed", flush=True)
    rules = {}
    for name, scores in oof.items():
        if not np.isfinite(scores).all():
            raise ValueError(f"incomplete calibration scores: {name}")
        mean = scores.mean(axis=0)
        threshold, point = length.best_at_recall(roles, mean, length.minimum_ship_hits(int(roles.sum())))
        loss = None if name == length.GUARD else length.balanced_loss(roles, mean)
        rules[name] = dict(threshold=threshold, fit_fold_out_point=point, oof_balanced_log_loss=loss)
    assert_controls(rules, read_json(REFERENCE / "lock.json")["rules"])
    lock = output / "lock.json"
    length.write_json(lock, dict(
        protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        folds=folds, rules=rules, seeds=length.SEEDS, batch=length.BATCH,
        teacher_updates=length.STEPS, feature_weight=FEATURE_WEIGHT, formal_confirmation_scored=False,
    ))
    print("All operating points locked.", flush=True)

    held = meta["split"] == "held"
    scores, full = fit_and_predict(cohort, total, days, np.arange(n_fit), np.flatnonzero(held))
    with np.load(cohort, allow_pickle=False) as archive:
        actual = archive["y"][held]
    held_days, held_iw = meta["day"][held], meta["iw"][held]
    length.require_parent_counts(actual, held_days, length.HELD, (119, 37))
    result = {name: length.checkpoint(actual, values, held_days, held_iw, rules[name]["threshold"])
              for name, values in scores.items()}
    assert_controls(result, read_json(REFERENCE / "results.json")["held"])
    length.write_json(output / "results.json", dict(
        lock_sha256=sha256(lock.read_bytes()).hexdigest(), full_fit=full, held=result,
        reproduced_existing_controls=True, formal_confirmation_scored=False,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3, 4))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    files = ("lock.json", "results.json")
    if not args.verify and any((HERE / name).exists() for name in files):
        raise FileExistsError("prior research receipts already exist")
    length.configure_torch()
    with TemporaryDirectory(prefix="rd_range_features_", dir=args.data) as tmp:
        work = Path(tmp)
        cohort = work / "cohort.npz"
        length.materialize_scratch(args.project, args.data, cohort)
        started = perf_counter()
        run(cohort, work, args.workers)
        elapsed = round(perf_counter() - started, 3)
        if args.verify:
            if any((work / name).read_bytes() != (HERE / name).read_bytes() for name in files):
                raise ValueError("independent run changed the lock or result")
            hashes = {name: sha256((work / name).read_bytes()).hexdigest() for name in files}
            length.write_json(HERE / "verification.json", dict(byte_exact=hashes, formal_confirmation_scored=False))
        else:
            for name in files:
                (work / name).replace(HERE / name)
            length.write_json(HERE / "runtime.json", dict(
                fit_calibration_and_holdout_seconds=elapsed, local_cpu=True,
                training_workers=args.workers, cohort_materialization_excluded=True,
            ))
    print(f"Completed training and evaluation in {elapsed} s.", flush=True)


if __name__ == "__main__":
    main()
