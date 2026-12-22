"""CPU-only detector evaluation on HRSID JPG VAL552.

python -I -B -X utf8 box_eval.py --gt train2017.json --boxes model_val.json --out metrics.json

Input is a dictionary from decimal image IDs to lists of [x1,y1,x2,y2,score].
Coordinates are continuous pixel edges. The official COCO box metrics retain
original annotation boxes and areas. Mask-derived boxes are a separate diagnostic.
"""
import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
import json
import math
from pathlib import Path
import platform
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rfdetr_prompt_20261222"))
import evaluate as source
from evaluate import digest, require
import numpy as np
from pycocotools import mask
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


IOU = (.50, .75, .90)
SCORES = (.01, .05, .10, .25, .50)
BINS = (("lt16", 0, 16), ("16_to_lt32", 16, 32), ("32_to_lt64", 32, 64), ("ge64", 64, math.inf))


def read_boxes(path, ids):
    raw = path.read_bytes()
    obj = json.loads(raw, object_pairs_hook=source.unique)
    require(isinstance(obj, dict) and obj.keys() == {str(i) for i in ids},
            "Expected exactly one entry for every validation image ID")
    rows = []
    empty = outside = 0
    for key, detections in obj.items():
        require(type(detections) is list and len(detections) <= 100, "Invalid detection list or cap")
        empty += int(not detections)
        for box in detections:
            require(type(box) is list and len(box) == 5 and
                    all(type(v) in (int, float) and math.isfinite(v) for v in box),
                    "Expected five finite numbers per box")
            x1, y1, x2, y2, score = map(float, box)
            require(x2 > x1 and y2 > y1 and math.isfinite((x2 - x1) * (y2 - y1))
                    and 0 <= score <= 1, "Degenerate box or score outside [0,1]")
            # No rounding, clipping or +1 correction. Record any out-of-frame coordinates.
            outside += int(min(x1, y1) < 0 or max(x2, y2) > 800)
            rows.append(dict(image_id=int(key), category_id=1, score=score,
                             bbox=[x1, y1, x2 - x1, y2 - y1]))
    return rows, dict(boxes_sha256=sha256(raw).hexdigest(), detections=len(rows),
                      empty_images=empty, boxes_outside_image=outside)


def percent(num, den):
    return 100. * int(num) / int(den) if den else None


def precision_recall(tp, n, ngt):
    require(0 <= tp <= min(n, ngt), "Invalid match accounting")
    return dict(tp=int(tp), fp=int(n - tp), fn=int(ngt - tp),
                precision=percent(tp, n), recall=percent(tp, ngt))


def official(gt, rows):
    """Use COCO bbox matching for AP and for all reported score operating points."""
    with redirect_stdout(StringIO()):
        db = COCO()
        db.dataset = deepcopy(gt)
        db.createIndex()
        if rows:
            dt = db.loadRes(deepcopy(rows))
        else:
            dt = COCO()
            dt.dataset = dict(gt, annotations=[])
            dt.createIndex()
        ev = COCOeval(db, dt, "bbox")
        ev.params.imgIds = sorted(db.imgs)
        ev.params.catIds = [1]
        ev.params.maxDets = [1, 10, 100]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    metrics = {k: float(ev.stats[i] * 100) for k, i in (("AP", 0), ("AP50", 1),
                                                         ("AP75", 2), ("AR100", 8))}
    require(all(math.isfinite(v) and 0 <= v <= 100 + 1.e-9 for v in metrics.values()),
            "Incomplete COCO metrics")
    parts = [r for r in ev.evalImgs if r is not None and r["aRng"] == ev.params.areaRng[0]]
    require(not any(np.any(r["gtIgnore"]) or np.any(r["dtIgnore"]) for r in parts),
            "Unexpected ignored annotations or predictions")
    scores = np.concatenate([r["dtScores"] for r in parts])
    hits = np.concatenate([r["dtMatches"] > 0 for r in parts], axis=1)
    require(len(scores) == len(rows) and sum(len(r["gtIds"]) for r in parts) == len(gt["annotations"]),
            "Mismatch with the full validation roster")
    points = {}
    for threshold in SCORES:
        active = scores >= threshold
        rec = {"detections": int(active.sum())}
        for t in IOU:
            idx = np.flatnonzero(np.isclose(ev.params.iouThrs, t)).item()
            rec["IoU%d" % round(t * 100)] = precision_recall(
                int(hits[idx, active].sum()), rec["detections"], len(gt["annotations"]))
        points[format(threshold, ".2f")] = rec
    return metrics, points


def describe(values):
    if not values:
        return None
    a = np.asarray(values, dtype=np.float64)
    return dict(mean=float(a.mean()), median=float(np.median(a)),
                mean_abs=float(np.abs(a).mean()), p90_abs=float(np.quantile(np.abs(a), .9)))


def error_profile(pairs):
    """Each pair stores (prediction xywh, tight raster xywh, IoU)."""
    errors = defaultdict(list)
    for (x, y, w, h), (tx, ty, tw, th), overlap in pairs:
        dx, dy = x + w / 2 - tx - tw / 2, y + h / 2 - ty - th / 2
        for k, val in (("center_x_px", dx), ("center_y_px", dy),
                       ("center_distance_px", math.hypot(dx, dy)),
                       ("width_px", w - tw), ("height_px", h - th),
                       ("width_error_pct", 100 * (w / tw - 1)),
                       ("height_error_pct", 100 * (h / th - 1)),
                       ("left_px", x - tx), ("top_px", y - ty),
                       ("right_px", x + w - tx - tw), ("bottom_px", y + h - ty - th),
                       ("IoU", overlap)):
            errors[k].append(val)
    return dict(pairs=len(pairs), errors={k: describe(v) for k, v in errors.items()})


def diagnostic_summary(items):
    n = len(items)
    best = [v for _, v, _ in items]
    pairs = [p for _, _, p in items if p is not None]
    coverage = {}
    for t in IOU:
        hits = sum(v >= t for v in best)
        coverage[format(t, ".2f")] = dict(hits=int(hits), percent=percent(hits, n))
    return dict(objects=n, coverage=coverage, best_IoU=describe(best),
                recall_matched50=percent(len(pairs), n), **error_profile(pairs))


def mask_diagnostics(gt, rows):
    """Measure coverage without exclusivity, then localize errors on unique pairs."""
    truth, preds = defaultdict(list), defaultdict(list)
    skipped = 0
    for ann in gt["annotations"]:
        seg = mask.merge(mask.frPyObjects(ann["segmentation"], 800, 800))
        if not mask.area(seg):
            skipped += 1
            continue
        truth[ann["image_id"]].append(mask.toBbox(seg).astype(np.float64).tolist())
    for d in rows:
        preds[d["image_id"]].append(d)
    items = []
    for iid, boxes in truth.items():
        ordered = sorted(preds[iid], key=lambda d: -d["score"])
        xywh = [d["bbox"] for d in ordered]
        overlaps = (mask.iou(xywh, boxes, [0] * len(boxes)) if xywh
                    else np.empty((0, len(boxes)), dtype=np.float64))
        require(np.isfinite(overlaps).all(), "Non-finite pairwise box IoU")
        best = overlaps.max(axis=0) if xywh else np.zeros(len(boxes))
        pairs = [None] * len(boxes)
        # Score-order matching, break exact IoU ties by original annotation order.
        for pred, scores in zip(xywh, overlaps):
            j = int(scores.argmax())
            if scores[j] >= .5:
                pairs[j] = (pred, boxes[j], float(scores[j]))
                overlaps[:, j] = -1
        items.extend((max(box[2:]), float(v), pair) for box, v, pair in zip(boxes, best, pairs))
    by_size = {name: diagnostic_summary([item for item in items if lo <= item[0] < hi])
               for name, lo, hi in BINS}
    require(sum(v["objects"] for v in by_size.values()) + skipped == len(gt["annotations"]),
            "Size breakdown failed to cover the annotation population")
    return dict(skipped_empty_masks=skipped, by_long_side_px=by_size, **diagnostic_summary(items))


def run(a):
    require(not a.out.exists(), "Choose a new output file")
    gt, groups = source.ground_truth(a.gt, "val")
    rows, counts = read_boxes(a.boxes, groups)
    metrics, thresholds = official(gt, rows)
    diagnostic = mask_diagnostics(gt, rows)
    require(digest(a.gt) == source.JPG_TRAIN and digest(a.boxes) == counts["boxes_sha256"],
            "An input changed during evaluation")
    report = dict(split="val", images=len(groups), annotations=len(gt["annotations"]),
                  groups=len(set(groups.values())), gt_sha256=source.JPG_TRAIN,
                  sorted_names_sha256=source.SPLITS["val"][3],
                  scoring_sha256=digest(Path(__file__)), roster_code_sha256=digest(Path(source.__file__)),
                  python=platform.python_version(), numpy=np.__version__, pycocotools=version("pycocotools"),
                  metric="COCO bbox, original annotation boxes and areas", max_dets=[1, 10, 100],
                  units="AP, AR, precision, recall and coverage in percent. IoU in [0,1].",
                  coordinates="Continuous xyxy edges, preserved without clipping or rounding.",
                  metrics=metrics, score_thresholds=thresholds,
                  threshold_rule="Score >= cutoff, COCO one-to-one matches on original boxes. "
                                 "Precision is null when there are no detections.",
                  mask_box_diagnostics=diagnostic,
                  diagnostic_rule="All scores. Tight axis-aligned boxes of nonempty COCO raster masks. "
                                  "Coverage counts each GT with any detection at the required box IoU. "
                                  "A detection may cover multiple GTs. Error statistics instead use unique "
                                  "score-ordered matches at IoU >= 0.50 with the best available GT box. "
                                  "Signed errors are prediction minus GT. Size is GT max(width,height) in pixels.",
                  **counts)
    payload = json.dumps(report, indent=2, allow_nan=False)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf-8") as f:
        f.write(payload + "\n")
    print(metrics, diagnostic["coverage"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gt", "boxes", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
