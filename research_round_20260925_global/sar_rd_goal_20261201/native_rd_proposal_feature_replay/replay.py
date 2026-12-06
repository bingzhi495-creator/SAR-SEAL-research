"""Replay frozen 300-round students at actual historical RD proposal centres."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy.fft import fft, fftshift
import torch

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / x) for x in
                ("native_rd_range_order_control", "native_rd_guard_center_sensitivity")]
import importlib.util

order_path = PUBLIC / "native_rd_range_order_control" / "study.py"
spec = importlib.util.spec_from_file_location("range_order_control", order_path)
order = importlib.util.module_from_spec(spec)
spec.loader.exec_module(order)
import sensitivity as prior
from materialize import make_views

length = order.length
feature = order.previous
HARD = "rd_hard_labels"
ARMS = (HARD, order.ALIGNED, order.SHUFFLED_ORDER)
CHOICES = ("nearest", "largest_original_score")
CENTRES = ("range_only", "azimuth_only", "actual_proposal_center")
RECEIPTS = ("lock.json", "results.json")


def rd_power(native_path, geometry, row, col):
    bounds = prior.supported_window(geometry, row, col, prior.PULSES)
    if bounds is None:
        return None
    native = native_path[bounds[0]]
    if not prior.supported_signal(native):
        return None
    if native.shape != (128, 33) or native.dtype != np.complex64:
        raise ValueError("Unexpected ordinary native readout")
    tapered = native.astype(np.complex128) * prior.HANN
    power = abs(fftshift(fft(tapered, axis=0, norm="ortho"), axes=0)) ** 2
    return prior.relative_db(power)


def shifted_views(rows):
    shifted = {name: np.full((len(rows), len(CENTRES), 128, 33), np.nan,
                             dtype=np.float32) for name in CHOICES}
    attempted = {name: 0 for name in CHOICES}
    metadata = {key: np.asarray([r[key] for r in rows]) for key in ("day", "iw", "label")}
    return shifted, attempted, metadata


def fill_shifted(project, rows, shifted, attempted):
    for day in sorted(prior.HELD):
        proposals = feature.read_json(prior.proposal_file(project, day))
        for index, native_row in enumerate(rows):
            if native_row["day"] != day:
                continue
            _, offsets = prior.ordinary_proposal_offsets(native_row, proposals)
            if not offsets:
                continue
            geom, row, col, path, _ = native_row["anchor"]
            raw = np.load(path, mmap_mode="r", allow_pickle=False)
            for name, (_, shift, pulses) in offsets.items():
                attempted[name] += 1
                row_shift = pulses / geom.slope
                for k, (dr, dc) in enumerate(((0., shift), (row_shift, 0.), (row_shift, shift))):
                    value = rd_power(raw, geom, row + dr, col + dc)
                    if value is not None:
                        shifted[name][index, k] = value


def fit_seed(rd, focused, labels, query, seed):
    rd, focused, query = (torch.from_numpy(x).unsqueeze(1) for x in (rd, focused, query))
    updates = length.exposures(len(labels))[1]
    batches = length.shared_batches(labels, seed, updates)
    teacher = length.fit_view(focused, labels, batches[:length.STEPS], seed)
    with torch.no_grad():
        aligned = feature.range_description(teacher.layers(focused))
        scrambled, _ = order.order_controls(aligned, np.arange(len(labels)))
    hard = length.trajectory(rd, labels, query, [updates], batches, seed, cosine=True)[0][0]
    return {HARD: hard,
            order.ALIGNED: feature.fit_feature_student(rd, labels, query, batches, seed, aligned),
            order.SHUFFLED_ORDER: feature.fit_feature_student(rd, labels, query, batches, seed, scrambled)}


def stored_records():
    paths = {HARD: PUBLIC / "native_rd_range_feature_distillation",
             order.ALIGNED: PUBLIC / "native_rd_range_order_control"}
    locks = {k: feature.read_json(v / "lock.json")["rules"] for k, v in paths.items()}
    results = {k: feature.read_json(v / "results.json")["held"] for k, v in paths.items()}
    selectors = {k: HARD if k == HARD else order.ALIGNED for k in (*ARMS, order.GUARD)}
    return ({k: locks[v][k] for k, v in selectors.items()},
            {k: results[v][k] for k, v in selectors.items()})


def fixed_point_scores(scores, metadata, rules, use):
    y, day, iw = (metadata[k][use] for k in ("label", "day", "iw"))
    return {name: length.checkpoint(y, score, day, iw, rules[name]["threshold"])
            for name, score in scores.items()}


def run(project, data, lock_path, result_path, workers):
    rows, _ = prior.ordinary_selected(project, data)
    fit_rows = [r for r in rows if r["day"] in length.FIT]
    held = [r for r in rows if r["day"] in length.HELD]
    y_fit = np.asarray([r["label"] for r in fit_rows], dtype=np.int32)
    length.require_parent_counts(y_fit, np.asarray([r["day"] for r in fit_rows]), length.FIT, (93,44))
    if len(held) != 156:
        raise ValueError("Expected the registered 156 historical objects")
    fit_rd, fit_focused = [], []
    for row in fit_rows:
        views, _, _ = make_views(row["anchor"], row["bounds"])
        fit_rd.append(views[1])
        fit_focused.append(views[2])
    fit_rd, fit_focused = map(np.stack, (fit_rd, fit_focused))
    rules, expected = stored_records()
    length.write_json(lock_path, dict(rules=rules, seed_order=list(length.SEEDS),
        update_count=length.exposures(len(y_fit))[1], sample_slots=41_112, batch=length.BATCH,
        fitting_count=len(y_fit), teacher_updates=length.STEPS, thresholds_retuned=False,
        protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        formal_confirmation_scored=False))
    print("Existing thresholds bound before historical proposal readout.", flush=True)
    centred = np.stack([rd_power(np.load(r["anchor"][3], mmap_mode="r", allow_pickle=False),
                                 *r["anchor"][:3]) for r in held])
    shifted, attempted, meta = shifted_views(held)
    fill_shifted(project, held, shifted, attempted)
    support = {name: np.isfinite(x).all(axis=(1,2,3)) for name, x in shifted.items()}
    if attempted != dict.fromkeys(CHOICES, 140) or [int(q.sum()) for q in support.values()] != [136, 137]:
        raise ValueError("Expected the verified candidate support")
    pieces = [centred]
    layout = {}
    end = len(centred)
    for name, views in shifted.items():
        scope = support[name]
        for index, view in enumerate(CENTRES):
            block = views[scope, index]
            layout[name, view] = slice(end, end+len(block))
            end += len(block)
            pieces.append(block)
    query = np.concatenate(pieces)
    with ProcessPoolExecutor(max_workers=workers, initializer=length.configure_torch) as executor:
        jobs = [executor.submit(fit_seed, fit_rd, fit_focused, y_fit, query, seed)
                for seed in length.SEEDS]
        heads = [j.result() for j in jobs]
    scores = {name: np.stack([pred[name] for pred in heads]) for name in ARMS}
    physics = length.guard_scores(query)[1]
    scores[order.GUARD] = np.broadcast_to(physics, (len(length.SEEDS), len(query)))
    length.require_parent_counts(meta["label"], meta["day"], length.HELD, (119,37))
    full = fixed_point_scores({k:v[:,:len(centred)] for k,v in scores.items()},
                              meta, rules, np.ones(len(centred),dtype=bool))
    for name in (*ARMS, order.GUARD):
        if full[name] != expected[name]:
            raise ValueError(f"Prior same-budget reference-centred result changed: {name}")
    analysis = {}
    original = feature.read_json(PUBLIC / "native_rd_guard_center_sensitivity" / "results.json")
    for name, mask in support.items():
        chosen = {view: {k:v[:,layout[name,view]] for k,v in scores.items()} for view in CENTRES}
        chosen["reference_center"] = {k:v[:,:len(centred)][:,mask] for k,v in scores.items()}
        result = {view: fixed_point_scores(pred, meta, rules, mask) for view, pred in chosen.items()}
        archive = original["same_rows_at_historical_proposal_centers"][name]["guard"][order.GUARD]
        for view, pred in chosen.items():
            old_threshold = original["thresholds_unchanged"][order.GUARD]
            control = prior.metrics(pred[order.GUARD][0], meta["label"][mask], old_threshold)
            target = archive[view]
            if control != target:
                raise ValueError(f"Prior physical control changed at {name}/{view}: {control} != {target}")
        analysis[name] = dict(associated=attempted[name], common_support=int(mask.sum()), metrics=result)
    length.write_json(result_path, dict(results=analysis, reference_center_full=full,
        old_physical_replay_exact=True, old_reference_center_exact=True,
        lock_sha256=sha256(lock_path.read_bytes()).hexdigest(), formal_confirmation_scored=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--workers", type=int, choices=(1,2,3), default=3)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any((HERE / name).exists() != args.verify for name in RECEIPTS):
        raise FileExistsError("Check the status of prior public receipts.")
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(prefix="rd_proposal_feature_", dir=args.data) as temp:
        work = Path(temp)
        run(args.project, args.data, *(work / n for n in RECEIPTS), args.workers)
        if args.verify:
            digests = {}
            for name in RECEIPTS:
                result = (work / name).read_bytes()
                if result != (HERE / name).read_bytes():
                    raise ValueError(f"Independent training changed {name}.")
                digests[name] = sha256(result).hexdigest()
            length.write_json(HERE / "verification.json", dict(byte_exact=digests, formal_confirmation_scored=False))
        else:
            for name in RECEIPTS:
                (work / name).replace(HERE / name)


if __name__ == "__main__":
    main()
