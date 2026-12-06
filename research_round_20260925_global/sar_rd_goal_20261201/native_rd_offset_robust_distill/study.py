"""Train with physically measured, common slant-range offsets at 300 rounds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "native_rd_proposal_feature_replay"
sys.path.insert(0, str(SOURCE))
import replay

length = replay.length
order = replay.order
feature = replay.feature
SHIFTS = (0, -8, 8, -16, 16)
FILES = ("lock.json", "results.json")


def early_views(rows):
    fit = np.zeros((len(rows), len(SHIFTS), 128, 33), dtype=np.float32)
    focused = np.zeros_like(fit)
    ready = np.zeros(fit.shape[:2], dtype=bool)
    for i, event in enumerate(rows):
        geo, row, col, path, focus = event["anchor"]
        native = np.load(path, mmap_mode="r", allow_pickle=False)
        if focus.suffix != ".tiff":
            raise ValueError("Expected an early ordinary complex focused TIFF")
        for j, shift in enumerate(SHIFTS):
            bounds = replay.prior.supported_window(geo, row, col + shift, 128)
            if (bounds is None or not replay.prior.supported_signal(native[bounds[0]])):
                continue
            try:
                views, _, _ = replay.make_views(event["anchor"], bounds)
            except ValueError:
                if j == 0:
                    raise
                continue
            fit[i,j], focused[i,j] = views[1], views[2]
            ready[i,j] = True
    if not ready[:,0].all():
        raise ValueError("Original centre must be available")
    return fit, focused, ready


def shared_shifts(ready, rows, seed):
    generator = np.random.default_rng(np.random.SeedSequence([seed, 303]))
    choices = ready[rows].copy()
    choices[:,:,0] = False
    trial = generator.random(choices.shape)
    selected = np.argmax(np.where(choices, trial, -1.), axis=2)
    selected[(~choices.any(axis=2)) | (generator.random(rows.shape) < .5)] = 0
    return selected


def train(fit, focus, ready, labels, ids, query):
    fit, focus = (torch.from_numpy(value).unsqueeze(2) for value in (fit, focus))
    query = torch.from_numpy(query).unsqueeze(1)
    hard = torch.from_numpy(labels.astype(np.float32))
    updates = length.exposures(len(ids))[1]
    scores = {arm: [] for arm in replay.ARMS}
    exposure = {}
    for seed in length.SEEDS:
        batches = length.shared_batches(labels, seed, updates)
        shift = shared_shifts(ready, batches, seed)
        exposure[str(seed)] = np.bincount(shift.ravel(), minlength=len(SHIFTS)).tolist()
        teacher = length.fit_view(focus[:,0], labels, batches[:length.STEPS], seed)
        with torch.no_grad():
            shape = focus.shape
            activation = teacher.layers(focus.reshape(-1,*shape[2:]))
            vector = feature.range_description(activation)
            wrong, _ = order.order_controls(vector, np.repeat(ids,len(SHIFTS)))
            aligned, wrong = (v.reshape(*shape[:2],-1) for v in (vector, wrong))
        for arm, targets in zip(replay.ARMS, (None, aligned, wrong), strict=True):
            torch.manual_seed(seed)
            model = length.CompactCNN()
            optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=updates-1, eta_min=.00002)
            for step, (row, dx) in enumerate(zip(batches, shift, strict=True), start=1):
                optimizer.zero_grad(set_to_none=True)
                updated = fit[row,dx]
                if targets is None:
                    logits = model(updated)
                    loss = F.binary_cross_entropy_with_logits(logits, hard[row])
                else:
                    activation, logits = feature.map_and_score(model, updated)
                    distance = 1. - (feature.range_description(activation)*targets[row,dx]).sum(dim=1)
                    loss = F.binary_cross_entropy_with_logits(logits, hard[row]) + feature.FEATURE_WEIGHT*distance.mean()
                loss.backward()
                optimizer.step()
                if step < updates:
                    scheduler.step()
            scores[arm].append(length.predict(model.eval(), query))
    return {k:np.asarray(v) for k,v in scores.items()}, dict(updates=updates,
          slots=updates*length.BATCH, shift_slots_by_seed=exposure, fitted=len(ids))


def fold(fit, focus, ready, y, ids, excluded, day):
    report, receipt = train(fit[~excluded], focus[~excluded], ready[~excluded], y[~excluded],
                            ids[~excluded], fit[excluded,0])
    return day, excluded, report, receipt


def evaluate(project, data, work, workers):
    rows, _ = replay.prior.ordinary_selected(project, data)
    early = [r for r in rows if r["day"] in length.FIT]
    days = np.asarray([r["day"] for r in early])
    labels = np.asarray([r["label"] for r in early],dtype=np.int32)
    length.require_parent_counts(labels, days, length.FIT, (93,44))
    fit, focused, ready = early_views(early)
    ids = np.arange(len(early))
    fold_scores = {arm: np.empty((len(length.SEEDS),len(early))) for arm in replay.ARMS}
    receipts = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=length.configure_torch) as pool:
        tasks = [pool.submit(fold, fit, focused, ready, labels, ids, days==day, day)
                 for day in np.unique(days)]
        for task in tasks:
            day, mask, scores, receipt = task.result()
            receipts[day] = receipt
            for arm in replay.ARMS:
                fold_scores[arm][:,mask] = scores[arm]
            print("Early fold complete:", day, flush=True)
        rules, _ = replay.stored_records()
        for arm, score in fold_scores.items():
            cutoff, point = length.best_at_recall(labels, score.mean(axis=0), length.minimum_ship_hits(int(labels.sum())))
            rules[arm] = dict(threshold=cutoff, fit_fold_out_point=point)
        lock = work / "lock.json"
        length.write_json(lock, dict(folds=receipts, rules=rules, shifts=SHIFTS,
                    early_support=[int(v) for v in ready.sum(axis=0)], batch=length.BATCH,
                    teacher_updates=length.STEPS, seed_order=length.SEEDS,
                    protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                    formal_confirmation_scored=False))
        print("Early-only operating points locked.", flush=True)
        held = [r for r in rows if r["day"] in length.HELD]
        centred = np.stack([replay.rd_power(np.load(r["anchor"][3], mmap_mode="r", allow_pickle=False),
                                           *r["anchor"][:3]) for r in held])
        shifted, attempted, meta = replay.shifted_views(held)
        replay.fill_shifted(project, held, shifted, attempted)
        use = {n:np.isfinite(a).all(axis=(1,2,3)) for n,a in shifted.items()}
        if [int(m.sum()) for m in use.values()] != [136,137]:
            raise ValueError("Historical matched evaluation support changed")
        query = np.concatenate((centred, *(shifted[n][m,-1] for n,m in use.items())))
        predictions, last = pool.submit(train, fit, focused, ready, labels, ids, query).result()
    guard = length.guard_scores(query)[1]
    predictions[order.GUARD] = np.broadcast_to(guard, (len(length.SEEDS),len(query)))
    finish = len(centred)
    result = {"reference_centres": replay.fixed_point_scores(
        {k:v[:,:finish] for k,v in predictions.items()}, meta, rules, np.ones(finish,dtype=bool))}
    old = feature.read_json(SOURCE/"results.json")
    for name, mask in use.items():
        start, finish = finish, finish + int(mask.sum())
        result[name] = replay.fixed_point_scores(
            {k:v[:,start:finish] for k,v in predictions.items()}, meta, rules, mask)
        if result[name][order.GUARD] != old["results"][name]["metrics"]["actual_proposal_center"][order.GUARD]:
            raise ValueError("The untrained method changed under the comparison")
    length.write_json(work/"results.json", dict(replay=result, full_fit=last,
                       lock_sha256=sha256(lock.read_bytes()).hexdigest(),
                       formal_confirmation_scored=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--workers",type=int,choices=(2,3,4,5),default=5)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    if any((HERE/name).exists()!=args.verify for name in FILES):
        raise FileExistsError("Check existing study receipts")
    with TemporaryDirectory(prefix="rd_offset_robust_",dir=args.data) as temp:
        out = Path(temp)
        evaluate(args.project,args.data,out,args.workers)
        if args.verify:
            hashes = {}
            for name in FILES:
                payload = (out/name).read_bytes()
                if payload != (HERE/name).read_bytes():
                    raise ValueError(f"Rebuilt receipt changed {name}")
                hashes[name] = sha256(payload).hexdigest()
            length.write_json(HERE/"verification.json",dict(byte_exact=hashes, formal_confirmation_scored=False))
        else:
            for name in FILES:
                (out/name).replace(HERE/name)


if __name__ == "__main__":
    main()
