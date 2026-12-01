"""One-to-one box matching and validation-only threshold selection."""

import numpy as np


def match_predictions(ground_truth, predictions, iou_threshold=0.5):
    available = {
        image_id: np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        for image_id, boxes in ground_truth.items()
    }
    used = {image_id: np.zeros(len(boxes), dtype=bool) for image_id, boxes in available.items()}
    matches = []
    for image_id, score, box in sorted(predictions, key=lambda pred: -pred[1]):
        targets = available[image_id]
        if len(targets) == 0:
            matches.append((score, False))
            continue
        box = np.asarray(box)
        overlap_wh = np.maximum(np.minimum(targets[:, 2:], box[2:]) - np.maximum(targets[:, :2], box[:2]), 0)
        intersection = overlap_wh.prod(axis=1)
        union = (targets[:, 2:] - targets[:, :2]).prod(axis=1) + (box[2:] - box[:2]).prod() - intersection
        ious = np.divide(intersection, union, out=np.zeros_like(union), where=union > 0)
        ious[used[image_id]] = -1
        best = ious.argmax()
        is_tp = bool(ious[best] >= iou_threshold)
        if is_tp:
            used[image_id][best] = True
        matches.append((score, is_tp))
    return matches


def summarize(matches, total, threshold):
    tp = sum(is_tp for score, is_tp in matches if score >= threshold)
    fp = sum(not is_tp for score, is_tp in matches if score >= threshold)
    return {
        "threshold": float(threshold), "tp": tp, "fp": fp, "fn": total - tp,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / total if total else None,
    }


def operating_point(matches, total, min_recall):
    """Use the highest cutoff reaching min_recall and retain its actual precision."""
    if total <= 0 or not 0 < min_recall <= 1:
        raise ValueError("Operating point needs positive truth and recall in (0, 1].")
    tp = 0
    cutoff = 0.0
    for score, is_tp in matches:
        tp += is_tp
        if tp / total >= min_recall:
            cutoff = score
            break
    return summarize(matches, total, cutoff)
