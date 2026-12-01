"""Date-held-out point classification on the original WaterScenes public sample.

Usage: python train_sparse.py /path/to/authors_sample.zip --out results.json
Outputs counts and metrics only. No camera stream or geographic information is read.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve
from threadpoolctl import threadpool_limits

HASH = "47d58bee113ff7b3534ebdd37b8f643e1cf19885880f2c9589661b12f0d7015d"
CLASSES = {-1: "no_object", 0: "pier", 1: "buoy", 2: "sailor",
           3: "ship", 4: "boat", 5: "vessel", 6: "kayak"}
MODELS = {"constant": [], "power": [2], "three": [0, 1, 2], "neighbor": list(range(6))}


def features(rows):
    basic = np.asarray([[float(row[k]) for k in ("range", "doppler", "power")] for row in rows])
    if not np.isfinite(basic).all():
        raise ValueError("Non-finite physical input")
    r, v, p = basic.T
    region = (np.abs(r[:, None] - r) <= 4.30 + 1e-9) & (np.abs(v[:, None] - v) <= 0.81 + 1e-9)
    np.fill_diagonal(region, False)
    counts = region.sum(axis=1)
    average = np.divide(region @ p, counts, out=p.copy(), where=counts > 0)
    largest = np.where(region, p[None, :], -np.inf).max(axis=1)
    return np.column_stack((basic, counts, average, np.where(counts > 0, largest - p, 0)))


def load_sample(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASH:
        raise ValueError("Archive differs from the original WaterScenes sample")
    records, X, labels, instance_ids, frames, days = [], [], [], [], [], []
    with ZipFile(path) as archive:
        records = sorted(PurePosixPath(p) for p in archive.namelist()
                         if PurePosixPath(p).parent.name == "radar" and p.endswith(".csv"))
        assert len(records) == 100
        for index, member in enumerate(records):
            day = datetime.fromtimestamp(float(member.stem), timezone.utc).date().isoformat()
            with archive.open(str(member)) as file:
                rows = list(csv.DictReader(io.TextIOWrapper(file, encoding="utf-8")))
            X.append(features(rows))
            labels.extend(int(row["label"]) for row in rows)
            instance_ids.extend(int(row["instance"]) for row in rows)
            frames.extend([index] * len(rows))
            days.extend([day] * len(rows))
    return np.vstack(X), np.array(labels), np.array(instance_ids), np.array(frames), np.array(days)


def counts_by_class(labels):
    return {name: int(np.sum(labels == key)) for key, name in CLASSES.items()}


def object_counts(labels, frames, instance_ids, pred):
    objects = Counter()
    selected = Counter()
    for frame, label, instance, flag in zip(frames, labels, instance_ids, pred):
        if label < 3:
            continue
        assert instance > 0
        key = (frame, label, instance)
        objects[key] += 1
        selected[key] += int(flag)
    return {"frame_instances": len(objects),
            "at_least_one": sum(selected[k] > 0 for k in objects),
            "at_least_half": sum(2 * selected[k] >= n for k, n in objects.items())}


def composition(labels, frames, instances):
    return {"frames": len(np.unique(frames)), "points": len(labels),
            "class_counts": counts_by_class(labels),
            "positive_points": int(np.sum(labels >= 3)),
            "positive_frames": len(np.unique(frames[labels >= 3])),
            "frame_instances": object_counts(labels, frames, instances, np.zeros(len(labels)))["frame_instances"]}


def metrics(y, s, threshold):
    pred = s >= threshold
    tp, fp = int(np.sum(pred & y)), int(np.sum(pred & ~y))
    fn, tn = int(np.sum(~pred & y)), int(np.sum(~pred & ~y))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "ap": float(average_precision_score(y, s)) if tp + fn and fp + tn else None}


def choose_threshold(y, score):
    precision, recall, levels = precision_recall_curve(y, score)
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=p + r > 0)
    return float(np.max(levels[f1 == f1.max()]))


def evaluate(labels, frames, instances, scores, threshold):
    pred = scores >= threshold
    result = metrics(labels >= 3, scores, threshold)
    result["objects"] = object_counts(labels, frames, instances, pred)
    result["negative_selected"] = {name: int(np.sum((labels == idx) & pred))
                                   for idx, name in CLASSES.items() if idx < 3}
    explicit = labels >= 0
    result["explicit_object_negative_only"] = metrics(labels[explicit] >= 3, scores[explicit], threshold)
    return result


def shuffle_reference(labels, days, scores, threshold):
    rng = np.random.default_rng(281)
    y = labels >= 3
    groups = [np.flatnonzero(days == d) for d in np.unique(days)]
    runs = []
    for _ in range(30):
        shuffled = y.copy()
        for idx in groups:
            shuffled[idx] = rng.permutation(y[idx])
        runs.append(metrics(shuffled, scores, threshold))
    ref = {}
    for k in ("ap", "precision", "recall"):
        nums = [r[k] for r in runs if r[k] is not None]
        ref[k] = (dict(mean=float(np.mean(nums)), min=float(np.min(nums)), max=float(np.max(nums)))
                  if nums else None)
    return ref


def run(archive):
    X, label, instance, frame, dates = load_sample(archive)
    days = np.unique(dates)
    assert len(days) == 12 and len(X) == 33648 and int(np.sum(label >= 3)) == 6044
    groups = dict(train=days[:6], calibration=days[6:8], test=days[8:])
    masks = {k: np.isin(dates, d) for k, d in groups.items()}
    train, calibration, test = (masks[k] for k in ("train", "calibration", "test"))
    y = label >= 3
    result = {"archive_sha256": HASH, "sklearn": sklearn.__version__, "numpy": np.__version__,
              "groups": {k: list(v) for k, v in groups.items()},
              "group_composition": {k: composition(label[m], frame[m], instance[m]) for k, m in masks.items()},
              "date_composition": {}, "models": {}}
    for d in days:
        m = dates == d
        result["date_composition"][d] = composition(label[m], frame[m], instance[m])
    if np.unique(y[train]).size < 2 or np.unique(y[calibration]).size < 2:
        result["status"] = "not_estimable"
        return result
    for name, cols in MODELS.items():
        if name == "constant":
            scores = np.full(len(label), y[train].mean())
        else:
            model = HistGradientBoostingClassifier(max_iter=60, learning_rate=0.08, max_leaf_nodes=7,
                                                   min_samples_leaf=30, l2_regularization=2,
                                                   early_stopping=False, random_state=281)
            model.fit(X[train][:, cols], y[train])
            scores = model.predict_proba(X[:, cols])[:, 1]
        threshold = choose_threshold(y[calibration], scores[calibration])
        item = {"threshold": threshold, "calibration": metrics(y[calibration], scores[calibration], threshold),
                "test": evaluate(label[test], frame[test], instance[test], scores[test], threshold),
                "test_days": {}, "permuted_within_test_dates": shuffle_reference(label[test], dates[test], scores[test], threshold)}
        for d in groups["test"]:
            m = dates == d
            item["test_days"][d] = evaluate(label[m], frame[m], instance[m], scores[m], threshold)
        defined = [v["ap"] for v in item["test_days"].values() if v["ap"] is not None]
        item["test_equal_date_ap"] = float(np.mean(defined)) if defined else None
        result["models"][name] = item
    result["status"] = "complete"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        result = run(args.archive)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
