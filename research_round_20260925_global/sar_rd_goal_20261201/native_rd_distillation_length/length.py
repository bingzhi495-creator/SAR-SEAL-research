"""Compare equal RD student lengths with aligned, shuffled and no SAR labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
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
PARENT = HERE.parent / "native_rd_parent_teacher"
sys.path.insert(0, str(PARENT))
from train import BATCH, SEEDS, STEPS, cohort_metadata, configure_torch, read_prefix, write_json
from models import CompactCNN, balanced_batches, fit_view, guard_scores, predict, shuffled_indices
from evaluate import best_at_recall, checkpoint, minimum_ship_hits, require_parent_counts, FIT, HELD

ARMS = ("rd_cnn", "rd_sar_teacher", "rd_group_class_shuffled_teacher")
SCHEDULES = ("180_steps", "300_exposures", "500_exposures")
COSINE_SCHEDULE = "300_cosine_exposures"
GUARD = "rd_pool3_guard_q75"


def exposures(rows):
    return (STEPS, ceil(300 * rows / BATCH), ceil(500 * rows / BATCH))


def shared_batches(roles, seed, updates):
    original = balanced_batches(roles, seed, STEPS, BATCH)
    if updates <= STEPS:
        return original[:updates]
    extra = balanced_batches(roles, seed + 1729, exposures(len(roles))[-1] - STEPS, BATCH)
    return np.concatenate((original, extra[:updates - STEPS]))


def load_power(cohort, key, total, count):
    data = read_prefix(cohort, key, total_n=total, take_n=count,
                       tail_shape=(128, 33), dtype=np.dtype("<f4"))
    if not np.isfinite(data).all() or np.max(np.abs(data)) > 1:
        raise ValueError(f"power normalization mismatch in {key}")
    return torch.from_numpy(data).unsqueeze(1)


def balanced_loss(roles, logits):
    per_row = np.logaddexp(0., logits) - roles * logits
    return float(.5 * (per_row[roles == 0].mean() + per_row[roles == 1].mean()))


def trajectory(fit, roles, query, counts, batches, seed, teacher=None, *, cosine=False):
    torch.manual_seed(seed)
    model = CompactCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=len(batches) - 1, eta_min=.00002,
    ) if cosine else None
    hard = torch.as_tensor(roles, dtype=torch.float32)
    temperature = 2.
    soft = None if teacher is None else torch.sigmoid(torch.as_tensor(teacher, dtype=torch.float32) / temperature)
    scores, losses = [], []
    for step, batch in enumerate(batches, start=1):
        optimizer.zero_grad(set_to_none=True)
        logits = model(fit[batch])
        loss = F.binary_cross_entropy_with_logits(logits, hard[batch])
        if soft is not None:
            soft_loss = F.binary_cross_entropy_with_logits(logits / temperature, soft[batch])
            loss = .5 * (loss + temperature**2 * soft_loss)
        loss.backward()
        optimizer.step()
        if scheduler is not None and step < len(batches):
            scheduler.step()
        if step in counts:
            model.eval()
            scores.append(predict(model, query))
            losses.append(balanced_loss(roles, predict(model, fit)))
            model.train()
    return scores, losses


def fold(path, total, fit_days, fit_ids, query_ids, *, contrast=False):
    n_fit = len(fit_days)
    with zipfile.ZipFile(path) as data:
        roles = read_prefix(data, "y", total_n=total, take_n=n_fit, tail_shape=(), dtype=np.dtype("<i4"))[fit_ids]
        rd = load_power(data, "rd", total, max(n_fit, int(max(query_ids)) + 1))
        focused = load_power(data, "focused", total, n_fit)[fit_ids]
    fit, query = rd[fit_ids], rd[query_ids]
    counts = exposures(len(roles))
    schedules = list(zip(SCHEDULES, counts, strict=True))
    plans = [(schedules, False)]
    if contrast:
        plans = [([schedules[1]], False), ([(COSINE_SCHEDULE, counts[1])], True)]
    updates = {name: step for plan, _ in plans for name, step in plan}
    names = [f"{arm}/{name}" for arm in ARMS for name in updates] + [GUARD]
    scores = {name: [] for name in names}
    losses = {name: [] for name in names if name != GUARD}
    shuffled_rows = []
    guard = guard_scores(query.numpy()[:, 0])[1]
    for seed in SEEDS:
        batches = shared_batches(roles, seed, max(updates.values()))
        teacher = predict(fit_view(focused, roles, batches[:STEPS], seed), focused)
        shuffled = shuffled_indices(fit_days[fit_ids], roles, seed=seed)
        shuffled_rows.append(int(np.count_nonzero(shuffled != np.arange(len(roles)))))
        for arm, soft in zip(ARMS, (None, teacher, teacher[shuffled]), strict=True):
            for plan, cosine in plans:
                checkpoints = [step for _, step in plan]
                predictions, fitted_losses = trajectory(fit, roles, query, checkpoints, batches, seed, soft,
                                                       cosine=cosine)
                for (name, _), prediction, fit_loss in zip(plan, predictions, fitted_losses, strict=True):
                    key = f"{arm}/{name}"
                    scores[key].append(prediction)
                    losses[key].append(fit_loss)
        scores[GUARD].append(guard)
    receipt = dict(fit_count=len(roles), updates=updates,
                   sample_slots={name: step * BATCH for name, step in updates.items()},
                   shuffled_rows_by_seed=shuffled_rows, fit_balanced_log_loss_by_seed=losses)
    return {key: np.asarray(value) for key, value in scores.items()}, receipt


def fold_job(path, days, total, excluded):
    ids = np.flatnonzero(days == excluded)
    scores, receipt = fold(path, total, days, np.flatnonzero(days != excluded), ids)
    return str(excluded), ids, scores, receipt


def run(path, output, workers):
    started = perf_counter()
    meta, n_fit = cohort_metadata(path)
    days = meta["day"][:n_fit]
    total = len(meta["day"])
    with zipfile.ZipFile(path) as data:
        roles = read_prefix(data, "y", total_n=total, take_n=n_fit, tail_shape=(), dtype=np.dtype("<i4"))
    require_parent_counts(roles, days, FIT, (93, 44))
    oof, details = {}, {}
    with ProcessPoolExecutor(max_workers=workers, initializer=configure_torch) as pool:
        jobs = [pool.submit(fold_job, path, days, total, excluded) for excluded in np.unique(days)]
        for job in as_completed(jobs):
            excluded, indices, scores, receipt = job.result()
            for arm, z in scores.items():
                oof.setdefault(arm, np.full((len(SEEDS), n_fit), np.nan))[:, indices] = z
            details[excluded] = receipt
            print("OOF complete", excluded, receipt["updates"], flush=True)
    rules = {}
    old_rules = json.loads((PARENT / "threshold_lock.json").read_bytes())["arms"]
    for arm, values in oof.items():
        assert np.isfinite(values).all()
        mean = values.mean(axis=0)
        cutoff, operating = best_at_recall(roles, mean, minimum_ship_hits(int(roles.sum())))
        rules[arm] = dict(threshold=cutoff, fit_fold_out_point=operating,
                          oof_balanced_log_loss=None if arm == GUARD else balanced_loss(roles, mean))
        if arm.endswith("/180_steps") or arm == GUARD:
            previous = old_rules[arm.split("/")[0]]
            assert cutoff == previous["threshold"] and operating == previous["fit_fold_out_point"], arm
    lock_path = output / "lock.json"
    write_json(lock_path, dict(protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                               seed_order=SEEDS, batch_size=BATCH, teacher_updates=STEPS,
                               fit_folds=dict(sorted(details.items())), rules=rules,
                               matches_previous_180_and_guard=True, formal_confirmation_scored=False))
    print("Operating points locked before held identity scoring.", flush=True)
    held = meta["split"] == "held"
    prediction, last = fold(path, total, days, np.arange(n_fit), np.flatnonzero(held))
    with np.load(path, allow_pickle=False) as data:
        actual = data["y"][held]
    held_days, held_iw = meta["day"][held], meta["iw"][held]
    require_parent_counts(actual, held_days, HELD, (119, 37))
    result = {arm: checkpoint(actual, scores, held_days, held_iw, rules[arm]["threshold"])
              for arm, scores in prediction.items()}
    past = json.loads((PARENT / "results.json").read_bytes())["results"]["parent_held"]
    for arm in ARMS:
        assert result[f"{arm}/180_steps"] == past[arm], arm
    assert result[GUARD] == past[GUARD]
    write_json(output / "results.json", dict(lock_sha256=sha256(lock_path.read_bytes()).hexdigest(),
                                            full_fit=last, held=result, matches_previous_180_and_guard=True,
                                            formal_confirmation_scored=False))
    print(f"Done in {perf_counter() - started:.1f} seconds.", flush=True)


def materialize_scratch(project, data, scratch):
    from materialize import materialize
    arrays, receipt = materialize(project, data)
    np.savez_compressed(scratch, **arrays)
    receipt["compressed_working_bytes"] = scratch.stat().st_size
    if receipt != json.loads((PARENT / "materialization.json").read_bytes()):
        raise ValueError("ordinary inputs disagree with the published materialization receipt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3, 4))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    configure_torch()
    with TemporaryDirectory(prefix="rd_matched_length_", dir=args.out.parent.parent) as work:
        temp = Path(work)
        cohort = temp / "cohort.npz"
        materialize_scratch(args.project, args.data, cohort)
        if args.verify:
            run(cohort, temp, args.workers)
            names = ("lock.json", "results.json")
            if any((temp / n).read_bytes() != (args.out / n).read_bytes() for n in names):
                raise ValueError("byte reproduction mismatch")
            receipt = {name: sha256((args.out / name).read_bytes()).hexdigest() for name in names}
            write_json(args.out / "verification.json", dict(byte_exact=receipt, formal_confirmation_scored=False))
        else:
            if (args.out / "lock.json").exists():
                raise FileExistsError("existing locked receipt")
            run(cohort, args.out, args.workers)


if __name__ == "__main__":
    main()
