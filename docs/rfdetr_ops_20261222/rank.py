"""FIT109-only calibration of RF-DETR detection scores. CPU, no model updates.

The SCIC control follows carrier/scic_rerank.py (IoU regression, score blend).
This single-view adaptation uses RLE geometry instead of cross-view votes.
Alternate target: fraction of COCO thresholds matched under original ordering.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

for var in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"
import cv2
import numpy as np
from pycocotools import mask
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"rfdetr_geofield_20261221/real"))
import metrics as m
cv2.setNumThreads(1)
GT = "HRSID_FIT_NATIVE_COCO_LAYOUT_ACTUAL_PRIVATE_20261109_01/train/_annotations.coco.json"
COHORT = "HRSID_FIT_NATIVE_QUERY_RETENTION_ACTUAL_PRIVATE_20261109_01/COHORT_PRIVATE.json"
FIT_SHA = "eecbed34d336916d750a5487b19149d5e3302b5886b26b655457d0652f0db19b"
FLOOR = .03
ALPHAS = (.15, .3, .5, .7, .9)
SEED = 5217
FEATURES = ["score", "log_area", "log_short", "log_long", "fill", "touch",
            "axis_width", "axis_length", "oriented_fill", "convexity", "perimeter_area",
            "connected_fraction", "higher_duplicate", "lower_support", "support_count",
            "log_neighbors", "neighbor_similarity", "log_detections", "score_ratio"]
ARMS = {"score_only": (1, "matches"), "scic_geometry": (6, "max_iou"),
        "geometry": (12, "matches"), "context": (len(FEATURES), "matches")}


def pinned(path, expected):
    data = path.read_bytes()
    m.require(sha256(data).hexdigest() == expected, path.name + " mismatch")
    return json.loads(data)


def fit_gt(root):
    raw = pinned(root/GT, "e95cf26cc60a2c6fb651e907541380a256f2df7b1e153244a6c0f803b0b19f8f")
    cohort = pinned(root/COHORT, "70e9a0e8fb30f5ba70b48b9067c1b95d07bfec23d6b248d92c5983727acceb6e")
    selected = {r["image_id"]: r["native_basename"] for r in cohort["images"] if r["core"]}
    imgs = [i for i in raw["images"] if i["id"] in selected]
    m.require(cohort["fit_only"] and len(imgs) == len(selected) == 109 and
              all(selected[i["id"]] == i["file_name"] for i in imgs) and
              len({i["file_name"].split("_")[0] for i in imgs}) == 109, "FIT109 membership")
    labels = [a for a in raw["annotations"] if a["image_id"] in selected]
    # The native FIT annotation table starts at zero, reserved by COCO for no match.
    for j, a in enumerate(labels, 1):
        a["id"] = j
    return dict(raw, images=imgs, annotations=labels)


def shape_features(rle, area):
    rects = m.runs(rle)
    if not rects:
        return [0.]*6
    x, y, w, h = map(int, mask.toBbox(rle))
    tile = np.zeros((h+2, w+2), np.uint8)
    for l, t, r, b in rects:
        tile[t-y+1:b-y+1, l-x+1:r-x+1] = 1
    pts = cv2.findNonZero(tile)
    a, b = sorted(cv2.minAreaRect(pts)[1])
    hull = cv2.convexHull(pts)
    tile_copy = tile.copy()
    cv2.fillConvexPoly(tile_copy, hull, 1)
    perimeter = np.count_nonzero(np.diff(tile, axis=0)) + np.count_nonzero(np.diff(tile, axis=1))
    comp = cv2.connectedComponentsWithStats(tile, connectivity=8)[2][1:, -1]
    return [np.log1p(a), np.log1p(b), area/((a+1)*(b+1)), area/cv2.countNonZero(tile_copy),
            perimeter/area, float(comp.max())/area]


def extract(rows, gt=None):
    """Native score floor applies to learning only. Every candidate survives evaluation."""
    labels, by_image = defaultdict(list), defaultdict(list)
    if gt is not None:
        for a in gt["annotations"]:
            m.require(not a["iscrowd"] and not a.get("ignore"), "Unexpected FIT ignore")
            labels[a["image_id"]].append(mask.merge(mask.frPyObjects(a["segmentation"], 800, 800)))
    for key, det in rows.items():
        by_image[key[0]].append((key, det))
    features, training, keys = [], [], []
    for iid, lst in by_image.items():
        scores = np.array([d["score"] for _, d in lst])
        rles = [d["segmentation"] for _, d in lst]
        n = int(np.count_nonzero(scores >= FLOOR))
        if not n:
            continue
        xywh = mask.toBbox(rles)
        sizes = mask.area(rles).astype(float)
        centers = xywh[:, :2] + xywh[:, 2:] / 2
        self_iou = np.asarray(mask.iou(rles[:n], rles, [0]*len(rles)))
        if gt is not None:
            g = labels[iid]
            ov = np.asarray(mask.iou(rles[:n], g, [0]*len(g))) if g else np.zeros((n, 0))
            # Same stable ordering and tie rule as COCO, no area filter, no crowds.
            hits = np.zeros(n)
            for t in np.linspace(.5, .95, 10):
                avail = np.ones(len(g), bool)
                for i, r in enumerate(ov):
                    good = np.flatnonzero((r >= t) & avail)
                    if len(good):
                        j = good[::-1][np.argmax(r[good[::-1]])]
                        avail[j] = False
                        hits[i] += .1
            training.extend(zip(hits, ov.max(axis=1) if g else np.zeros(n)))
        for i, (key, _) in enumerate(lst[:n]):
            s, p = scores[i], sizes[i]
            x, y, w, h = xywh[i]
            width, length = sorted((w, h))
            sim = self_iou[i]
            other = np.arange(len(lst)) != i
            close = np.linalg.norm(centers - centers[i], axis=1) <= max(16, np.hypot(w, h))
            neighbors = close & other & (scores > .2) & (sizes > 0)
            features.append([s, np.log1p(p), np.log1p(width), np.log1p(length), p/max(1, w*h),
                             int(x == 0 or y == 0 or x+w == 800 or y+h == 800),
                             *shape_features(rles[i], p),
                             sim[:i].max(initial=0), sim[i+1:].max(initial=0),
                             int(np.count_nonzero(sim[other] >= .5)),
                             np.log1p(neighbors.sum()), sim[neighbors].max(initial=0),
                             np.log1p((scores > .2).sum()), s/scores[0]])
            keys.append(key)
    x = np.asarray(features, dtype=float)
    m.require(x.shape == (len(keys), len(FEATURES)) and np.isfinite(x).all(), "Invalid features")
    return keys, x, np.asarray(training)


def model():
    return HistGradientBoostingRegressor(max_iter=70, learning_rate=.07, max_leaf_nodes=7,
                                        min_samples_leaf=20, l2_regularization=2.,
                                        early_stopping=False, random_state=SEED)


def rescored(rows, keys, predicted, alpha):
    out = dict(rows)
    for k, q in zip(keys, np.clip(predicted, 0, 1)):
        s = rows[k]["score"]
        out[k] = dict(rows[k], score=float((1-alpha)*s + alpha*q))
    return out


def fit(root, folder, select=True):
    gt = fit_gt(root)
    rows, digest = m.predictions(folder, {i["id"]: [800, 800] for i in gt["images"]})
    m.require(digest == FIT_SHA, "Unexpected FIT predictions")
    keys, x, y = extract(rows, gt)
    ids = np.array([k[0] for k in keys])
    groups = np.array(sorted(i["id"] for i in gt["images"]))
    folds = list(KFold(5, shuffle=True, random_state=SEED).split(groups))
    report = dict(fit_predictions_sha256=digest, images=len(groups), instances=len(gt["annotations"]),
                  candidates=len(rows), learned_support=len(keys), floor=FLOOR, sklearn=sklearn.__version__,
                  seed=SEED, model=model().get_params(), features=FEATURES, arms={})
    if select:
        report["reference"] = m.coco_score(gt, rows)[0]
    final = {}
    for name, (dim, target) in ARMS.items():
        label = y[:, 0 if target == "matches" else 1]
        if select:
            values = np.full(len(keys), np.nan)
            for _, held in folds:
                test = np.isin(ids, groups[held])
                reg = model().fit(x[~test, :dim], label[~test])
                values[test] = reg.predict(x[test, :dim])
            m.require(np.isfinite(values).all(), "Incomplete OOF support")
            swept = {a: m.coco_score(gt, rescored(rows, keys, values, a))[0] for a in ALPHAS}
            chosen = max(ALPHAS, key=lambda a: swept[a]["AP"])
            report["arms"][name] = dict(target=target, n_features=dim, oof=swept, alpha=chosen)
            print(name, chosen, swept[chosen]["AP"], swept[chosen]["AP75"], flush=True)
        final[name] = model().fit(x[:, :dim], label)
    if select:
        names = [k for k in ARMS if k != "score_only"]
        report["selected"] = max(names, key=lambda n: max(v["AP"] for v in report["arms"][n]["oof"].values()))
        print("Reference", report["reference"], "Selected", report["selected"], flush=True)
    return final, report


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, allow_nan=False, indent=2)+"\n", encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "fit", "out"):
        p.add_argument("--"+arg, type=Path, required=True)
    args = p.parse_args()
    _, report = fit(args.root, args.fit)
    write(args.out, report)


if __name__ == "__main__":
    main()
