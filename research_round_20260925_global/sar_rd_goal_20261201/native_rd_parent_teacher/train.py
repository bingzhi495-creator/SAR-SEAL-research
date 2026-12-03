"""Generate fit-only OOF scores, then final scores after a verified threshold lock."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import time
import zipfile

import numpy as np
from numpy.lib import format as npformat
import torch

from models import CompactCNN, balanced_batches, fit_view, guard_scores, predict, shuffled_indices


VIEWS = ("rc", "focused", "rd")
METHODS = ("rc_cnn", "focused_cnn", "rd_cnn", "rd_sar_teacher",
           "rd_group_shuffled_teacher", "rd_group_class_shuffled_teacher",
           "rd_peak_guard_q75", "rd_pool3_guard_q75")
SEEDS = (11, 29, 47)
STEPS = 180
BATCH = 24
OOF_WORKERS = 3
TORCH_THREADS = 2
VIEW_SHAPE = (128, 33)


def cohort_metadata(path):
    with np.load(path, allow_pickle=False) as data:
        rows = {name: data[name] for name in ("day", "iw", "split", "outside_fit")}
    if not all(row.ndim == 1 and len(row) == len(rows["day"]) for row in rows.values()):
        raise ValueError("cohort row metadata disagree")
    fit_n = np.count_nonzero(rows["split"] == "fit")
    if not np.array_equal(rows["split"] == "fit", np.arange(len(rows["day"])) < fit_n):
        raise ValueError("fit rows must be contiguous and first in this scratch cohort")
    groups = {}
    for split in ("fit", "cal", "held"):
        groups[split] = np.unique(rows["day"][rows["split"] == split])
    if list(map(len, groups.values())) != [5, 1, 4] or sum(map(len, groups.values())) != len(np.unique(rows["day"])):
        raise ValueError("expected ten disjoint parent dates over fit/cal/held (5/1/4)")
    if np.any(~np.isin(rows["split"], ("fit", "cal", "held"))):
        raise ValueError("unsupported split code")
    return rows, int(fit_n)


def read_prefix(zip_file, key, *, total_n, take_n, tail_shape, dtype):
    """Stream the registered prefix without materializing calibration or held roles."""
    with zip_file.open(f"{key}.npy") as buffer:
        version = npformat.read_magic(buffer)
        if version == (1, 0):
            shape, fortran_order, stored_dtype = npformat.read_array_header_1_0(buffer)
        elif version == (2, 0):
            shape, fortran_order, stored_dtype = npformat.read_array_header_2_0(buffer)
        else:
            raise ValueError(f"unsupported NPY version: {version}")
        if shape != (total_n, *tail_shape) or fortran_order or stored_dtype != dtype:
            raise ValueError(f"{key} row format differs from the admitted cohort")
        element_count = int(take_n * np.prod(tail_shape, dtype=int))
        byte_count = element_count * stored_dtype.itemsize
        payload = buffer.read(byte_count)
        if len(payload) != byte_count:
            raise ValueError(f"{key} has incomplete row payload")
    return np.frombuffer(payload, dtype=stored_dtype).reshape((take_n, *tail_shape)).copy()


def load_views_and_fit_roles(path, total_n, fit_n, score_n):
    with zipfile.ZipFile(path) as cohort:
        y = read_prefix(cohort, "y", total_n=total_n, take_n=fit_n, tail_shape=(), dtype=np.dtype("<i4"))
        views = {}
        for key in VIEWS:
            data = read_prefix(cohort, key, total_n=total_n, take_n=score_n,
                               tail_shape=VIEW_SHAPE, dtype=np.dtype("<f4"))
            if not np.isfinite(data).all() or np.any(np.abs(data) > 1):
                raise ValueError(f"{key} must be finite in the registered normalized dB scale")
            views[key] = torch.from_numpy(data).unsqueeze(1)
    return views, y


def fold_score(views, fit_rows, score_rows, all_fit_y, all_fit_days):
    fit_y = all_fit_y[fit_rows]
    fit_days = all_fit_days[fit_rows]
    fit_views = {name: power[fit_rows] for name, power in views.items()}
    score_views = {name: power[score_rows] for name, power in views.items()}
    logits = np.empty((len(METHODS), len(SEEDS), len(score_rows)), dtype=np.float64)
    guard_controls = guard_scores(score_views["rd"].numpy()[:, 0])
    logits[6:] = guard_controls[:, None, :]
    shuffle_counts = []
    for seed_index, seed in enumerate(SEEDS):
        batches = balanced_batches(fit_y, seed, STEPS, BATCH)
        for view_index, name in enumerate(VIEWS):
            model = fit_view(fit_views[name], fit_y, batches, seed)
            logits[view_index, seed_index] = predict(model, score_views[name])
            if name == "focused":
                teacher = predict(model, fit_views[name])
        shuffled = shuffled_indices(fit_days, seed=seed)
        class_shuffled = shuffled_indices(fit_days, fit_y, seed=seed)
        shuffle_counts.append([
            int(np.sum(source != np.arange(len(fit_y))))
            for source in (shuffled, class_shuffled)
        ])
        for student_index, soft_labels in enumerate((teacher, teacher[shuffled], teacher[class_shuffled]), start=3):
            model = fit_view(fit_views["rd"], fit_y, batches, seed, teacher=soft_labels)
            logits[student_index, seed_index] = predict(model, score_views["rd"])
    return logits, shuffle_counts


def summary_for_fit(stage, count, receipts):
    return {"stage": stage, "fit_count": count, "methods": METHODS, "seeds": SEEDS,
            "training_updates_per_cnn": STEPS, "batch_rows": BATCH, "balanced_rows_per_role": BATCH // 2,
            "cpu_threads_per_fit": TORCH_THREADS, "oof_workers": OOF_WORKERS, "cnn_parameters": sum(p.numel() for p in CompactCNN().parameters()),
            "optimizer": {"name": "AdamW", "learning_rate": 0.002, "weight_decay": 0.01},
            "distillation": {"teacher": "focused VH", "same_fit_rows_as_student": True,
                             "temperature": 2, "hard_label_weight": 0.5, "soft_label_weight_before_T_squared": 0.5,
                             "control_changed_target_count_order": ["group", "group_and_class"]},
            "input_views": {"shape": VIEW_SHAPE, "inputs": list(VIEWS), "channels": 1,
                            "input_scale": "normalized per-view clipped relative power in dB"},
            "guard_controls": {"guard": "Q75 of linear relative power, absolute range offsets 6–16",
                               "candidate_peak": "maximum per-pixel power over range offsets −2 to +2 and all Doppler",
                               "candidate_pool3": "maximum 3×3 mean power, same allowed centers; Doppler wraps",
                               "units": "candidate-to-guard dB"},
            "np_version": np.__version__, "torch_version": torch.__version__,
            "score_calibration_or_held_read": stage == "final_score",
            "labels_read": "fit prefix only", "parent_fits": receipts}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_scores(path, **scores):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as output:
        np.savez_compressed(output, method_names=METHODS, seeds=SEEDS, **scores)
    temporary.replace(path)


def configure_torch():
    torch.set_num_threads(TORCH_THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def fit_parent_fold(path, total_n, fit_days, excluded_day):
    fold_started = time.perf_counter()
    fit_n = len(fit_days)
    views, fit_y = load_views_and_fit_roles(path, total_n, fit_n, fit_n)
    train_rows = np.flatnonzero(fit_days != excluded_day)
    score_rows = np.flatnonzero(fit_days == excluded_day)
    result, shuffle_counts = fold_score(views, train_rows, score_rows, fit_y, fit_days)
    receipt = {"left_out_parent_date": str(excluded_day), "fit_rows": len(train_rows),
               "fit_role_counts_nonship_ship": np.bincount(fit_y[train_rows], minlength=2).tolist(),
               "scored_oof_rows": len(score_rows), "changed_teacher_targets": shuffle_counts}
    return score_rows, result, receipt, time.perf_counter() - fold_started


def generate_oof(args, rows, fit_n):
    started = time.perf_counter()
    total_n = len(rows["day"])
    fit_days, fit_iw = rows["day"][:fit_n], rows["iw"][:fit_n]
    with zipfile.ZipFile(args.cohort) as cohort:
        fit_y = read_prefix(cohort, "y", total_n=total_n, take_n=fit_n, tail_shape=(), dtype=np.dtype("<i4"))
    logits = np.full((len(METHODS), len(SEEDS), fit_n), np.nan)
    receipts = []
    with ProcessPoolExecutor(max_workers=OOF_WORKERS, initializer=configure_torch) as pool:
        futures = [pool.submit(fit_parent_fold, args.cohort, total_n, fit_days, day)
                   for day in np.unique(fit_days)]
        for future in as_completed(futures):
            score_rows, result, receipt, elapsed = future.result()
            logits[:, :, score_rows] = result
            receipts.append(receipt)
            print(f"OOF parent {receipt['left_out_parent_date']}: {receipt['fit_rows']} fit, {len(score_rows)} OOF "
                  f"rows, {elapsed:.1f}s", flush=True)
    if not np.all(np.isfinite(logits)):
        raise ValueError("OOF scores did not cover all eligible fit rows")
    receipts.sort(key=lambda receipt: receipt["left_out_parent_date"])
    summary = summary_for_fit("fit_oof", fit_n, receipts)
    summary["runtime_seconds"] = round(time.perf_counter() - started, 1)
    write_json(args.oof_summary, summary)
    write_scores(args.oof_scores, y=fit_y, day=fit_days, iw=fit_iw, logits=logits)


def load_verified_oof(args, rows, fit_n):
    lock = json.loads(args.threshold_lock.read_text(encoding="utf-8"))
    expected = lock["oof_scores_sha256"]
    if sha256(args.oof_scores.read_bytes()).hexdigest() != expected:
        raise ValueError("threshold lock was not made from this OOF score archive")
    with np.load(args.oof_scores, allow_pickle=False) as oof:
        if not (np.array_equal(oof["method_names"], METHODS) and np.array_equal(oof["seeds"], SEEDS)
                and np.array_equal(oof["day"], rows["day"][:fit_n])
                and np.array_equal(oof["iw"], rows["iw"][:fit_n])):
            raise ValueError("threshold lock refers to different OOF method, seed or cohort rows")
        scores = oof["logits"]
    if scores.shape != (len(METHODS), len(SEEDS), fit_n) or not np.all(np.isfinite(scores)):
        raise ValueError("invalid locked OOF score array")
    return scores


def generate_final(args, rows, fit_n):
    started = time.perf_counter()
    oof_scores = load_verified_oof(args, rows, fit_n)
    total_n = len(rows["day"])
    views, fit_y = load_views_and_fit_roles(args.cohort, total_n, fit_n, total_n)
    logits, shuffle_counts = fold_score(views, np.arange(fit_n), np.arange(total_n), fit_y, rows["day"][:fit_n])
    if not np.all(np.isfinite(logits)):
        raise ValueError("one or more final scores are not finite")
    receipts = [{"fit_rows": fit_n, "fit_role_counts_nonship_ship": np.bincount(fit_y, minlength=2).tolist(),
                 "changed_teacher_targets": shuffle_counts}]
    summary = summary_for_fit("final_score", fit_n, receipts)
    summary.update({"scored_cohort_rows": total_n, "runtime_seconds": round(time.perf_counter() - started, 1)})
    write_json(args.summary, summary)
    write_scores(args.scores, **rows, logits=logits, fit_oof_logits=oof_scores)
    print(f"Final locked inference completed for {total_n} common rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--oof-scores", type=Path, required=True)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--oof-summary", type=Path)
    stage.add_argument("--scores", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--threshold-lock", type=Path)
    args = parser.parse_args()
    if args.scores and (args.summary is None or args.threshold_lock is None):
        parser.error("final scoring needs --summary and --threshold-lock")
    rows, fit_n = cohort_metadata(args.cohort)
    if args.oof_summary:
        generate_oof(args, rows, fit_n)
    else:
        configure_torch()
        generate_final(args, rows, fit_n)


if __name__ == "__main__":
    main()
