"""Extend matched offset-aware SAR to RD distillation and preserve its 300-round exposure prefix."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "native_rd_offset_robust_distill"
spec = spec_from_file_location("offset_robust_prior", PRIOR / "study.py")
old = module_from_spec(spec)
spec.loader.exec_module(old)
replay, length, order, feature = old.replay, old.length, old.order, old.feature
FILES = old.FILES


def make_schedule(availability, roles, seed, rounds):
    short_updates, long_updates = length.exposures(len(roles))[1:]
    if rounds not in (300, 500):
        raise ValueError("schedule must be 300 or 500 equivalent rounds")
    updates = short_updates if rounds == 300 else long_updates
    batches = length.shared_batches(roles, seed, updates)
    prefix = old.shared_shifts(availability, batches[:short_updates], seed)
    if rounds == 300:
        return batches, prefix
    remaining = old.shared_shifts(availability, batches[short_updates:], seed + 4099)
    return batches, np.concatenate((prefix, remaining))


def fit_students(fit, focused, ready, labels, ids, query):
    fit, focused = (torch.from_numpy(values).unsqueeze(2) for values in (fit, focused))
    query = torch.from_numpy(query).unsqueeze(1)
    role = torch.from_numpy(labels.astype(np.float32))
    scores = {arm: [] for arm in replay.ARMS}
    exposure = {}
    for seed in length.SEEDS:
        batches, shifts = make_schedule(ready, labels, seed, 500)
        exposure[str(seed)] = np.bincount(shifts.ravel(), minlength=len(old.SHIFTS)).tolist()
        teacher = length.fit_view(focused[:, 0], labels, batches[:length.STEPS], seed)
        with torch.no_grad():
            shape = focused.shape
            response = feature.range_description(teacher.layers(focused.reshape(-1, *shape[2:])))
            shuffled, _ = order.order_controls(response, np.repeat(ids, len(old.SHIFTS)))
            correct, shuffled = (values.reshape(*shape[:2], -1) for values in (response, shuffled))
        for arm, targets in zip(replay.ARMS, (None, correct, shuffled), strict=True):
            torch.manual_seed(seed)
            model = length.CompactCNN()
            optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=len(batches) - 1, eta_min=.00002)
            for step, (row, shift) in enumerate(zip(batches, shifts, strict=True), start=1):
                optimizer.zero_grad(set_to_none=True)
                inputs = fit[row, shift]
                if targets is None:
                    loss = F.binary_cross_entropy_with_logits(model(inputs), role[row])
                else:
                    activation, logits = feature.map_and_score(model, inputs)
                    distance = 1. - (feature.range_description(activation) * targets[row, shift]).sum(dim=1)
                    loss = F.binary_cross_entropy_with_logits(logits, role[row]) + feature.FEATURE_WEIGHT * distance.mean()
                loss.backward()
                optimizer.step()
                if step < len(batches):
                    scheduler.step()
            scores[arm].append(length.predict(model.eval(), query))
    receipt = dict(updates=len(batches), slots=len(batches) * length.BATCH,
                   shift_slots_by_seed=exposure, fitted=len(ids))
    return {arm: np.asarray(values) for arm, values in scores.items()}, receipt


def evaluate(project, data, work, workers):
    rows, _ = replay.prior.ordinary_selected(project, data)
    early = [row for row in rows if row["day"] in length.FIT]
    days = np.asarray([row["day"] for row in early])
    labels = np.asarray([row["label"] for row in early], dtype=np.int32)
    length.require_parent_counts(labels, days, length.FIT, (93, 44))
    fit, focus, ready = old.early_views(early)
    ids = np.arange(len(early))
    fold_scores = {arm: np.empty((len(length.SEEDS), len(early))) for arm in replay.ARMS}
    receipts = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=length.configure_torch) as pool:
        jobs = {}
        for day in np.unique(days):
            keep = days != day
            task = pool.submit(fit_students, fit[keep], focus[keep], ready[keep],
                               labels[keep], ids[keep], fit[~keep, 0])
            jobs[task] = day, ~keep
        for task in as_completed(jobs):
            day, mask = jobs[task]
            scores, receipts[day] = task.result()
            for arm, values in scores.items():
                fold_scores[arm][:, mask] = values
            print(f"Early fold {day}: {receipts[day]['updates']} updates per arm and seed.", flush=True)
        rules, _ = replay.stored_records()
        for arm, values in fold_scores.items():
            cutoff, point = length.best_at_recall(labels, values.mean(axis=0),
                                                   length.minimum_ship_hits(int(labels.sum())))
            rules[arm] = dict(threshold=cutoff, fit_fold_out_point=point)
        lock = work / "lock.json"
        length.write_json(lock, dict(epochs_equivalent=500, folds=dict(sorted(receipts.items())), rules=rules,
            shifts=old.SHIFTS, early_support=ready.sum(axis=0).tolist(), batch=length.BATCH,
            teacher_updates=length.STEPS, seed_order=length.SEEDS,
            protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
            formal_confirmation_scored=False))
        print("Early-only thresholds locked.", flush=True)
        held = [row for row in rows if row["day"] in length.HELD]
        centres = np.stack([replay.rd_power(np.load(row["anchor"][3], mmap_mode="r", allow_pickle=False),
                                             *row["anchor"][:3]) for row in held])
        shifted, attempted, meta = replay.shifted_views(held)
        replay.fill_shifted(project, held, shifted, attempted)
        scopes = {name: np.isfinite(values).all(axis=(1, 2, 3)) for name, values in shifted.items()}
        if attempted != dict.fromkeys(replay.CHOICES, 140) or [int(m.sum()) for m in scopes.values()] != [136, 137]:
            raise ValueError("Registered proposal readout support changed")
        query = np.concatenate((centres, *(shifted[name][mask, -1] for name, mask in scopes.items())))
        predictions, last = pool.submit(fit_students, fit, focus, ready, labels, ids, query).result()
    predictions[order.GUARD] = np.broadcast_to(length.guard_scores(query)[1], (len(length.SEEDS), len(query)))
    offset = 0
    comparison = feature.read_json(PRIOR / "results.json")["replay"]
    metrics = {}
    all_scopes = {"reference_centres": np.ones(len(centres), dtype=bool), **scopes}
    for name, mask in all_scopes.items():
        end = offset + int(mask.sum())
        block = {arm: values[:, offset:end] for arm, values in predictions.items()}
        metrics[name] = replay.fixed_point_scores(block, meta, rules, mask)
        if metrics[name][order.GUARD] != comparison[name][order.GUARD]:
            raise ValueError(f"Untrained physical control changed: {name}")
        offset = end
    length.write_json(work / "results.json", dict(replay=metrics, full_fit=last,
        lock_sha256=sha256(lock.read_bytes()).hexdigest(), matches_all_prior_untrained_controls=True,
        formal_confirmation_scored=False))


def check_replay(original, replayed):
    locks, results, hashes = [], [], []
    for root in (original, replayed):
        payloads = {name: (root / name).read_bytes() for name in FILES}
        digests = {name: sha256(payload).hexdigest() for name, payload in payloads.items()}
        lock = json.loads(payloads["lock.json"])
        result = json.loads(payloads["results.json"])
        if result.pop("lock_sha256") != digests["lock.json"]:
            raise ValueError("Results refer to a different calibration lock")
        locks.append(lock)
        results.append(result)
        hashes.append(digests)
    if locks[0] != locks[1] or results[0] != results[1]:
        raise ValueError("Independent replay changed a calibration or result value")
    return dict(semantic_match=True, byte_exact_against_original=hashes[0] == hashes[1],
                original_sha256=hashes[0], rebuilt_sha256=hashes[1],
                formal_confirmation_scored=False)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--workers", type=int, choices=(3, 4, 5), default=5)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any((HERE / name).exists() != args.verify for name in FILES):
        raise FileExistsError("Check existing anonymous study receipts")
    started = perf_counter()
    with TemporaryDirectory(prefix="rd_offset_robust_500_", dir=args.data) as scratch:
        out = Path(scratch)
        evaluate(args.project, args.data, out, args.workers)
        if args.verify:
            receipt = check_replay(HERE, out)
            length.write_json(HERE / "verification.json", receipt)
        else:
            for name in FILES:
                (out / name).replace(HERE / name)
            length.write_json(HERE / "runtime.json", dict(
                total_pair_rebuild_fit_calibration_replay_seconds=round(perf_counter() - started, 3),
                device="local CPU", workers=args.workers))
    print(f"Finished in {perf_counter() - started:.1f} seconds.", flush=True)


if __name__ == "__main__":
    main()
