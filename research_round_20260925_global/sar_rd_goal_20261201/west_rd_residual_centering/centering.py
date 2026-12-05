"""Estimate per-scene centers using only the original scores and support masks."""

from functools import partial

import numpy as np


BINS = (-1., -.5, 0., .5, 1.)
MIN_GROUP = 64
WIDTH = 1.


def center(raw, margin, supports, mode):
    if mode not in ("global", "score", "score_support"):
        raise ValueError(f"Unknown residual center {mode!r}")
    union = supports["union"]
    result = np.zeros_like(raw)
    if not union.any():
        return result

    def center_rows(mask):
        values = raw[:, mask]
        result[:, mask] = np.clip(values - np.median(values, axis=1, keepdims=True), -WIDTH, WIDTH)

    center_rows(union)
    if mode == "global":
        return result
    group = np.searchsorted(BINS, margin, side="right")
    availability = supports["short"].astype(int) + 2 * supports["old"].astype(int)
    for index in np.unique(group[union]):
        in_score = union & (group == index)
        if in_score.sum() >= MIN_GROUP:
            center_rows(in_score)
        if mode == "score_support":
            # The two availability flags define three groups in the union.
            for flags in (1, 2, 3):
                mask = in_score & (availability == flags)
                if mask.sum() >= MIN_GROUP:
                    center_rows(mask)
    return result


def rms_shrink(raw, centered, union):
    out = np.zeros_like(raw)
    if union.any():
        rms_source = np.linalg.norm(raw[:, union], axis=1, keepdims=True)
        rms_target = np.linalg.norm(centered[:, union], axis=1, keepdims=True)
        ratio = np.divide(rms_target, rms_source, out=np.zeros_like(rms_source), where=rms_source > 0)
        out[:, union] = raw[:, union] * np.clip(ratio, 0., 1.)
    return out


def diagnostics(result, raw, union):
    values = result[:, union]
    if not union.any():
        return {"scored": 0}
    return dict(scored=int(union.sum()),
                raw_median_by_replica=np.median(raw[:, union], axis=1).tolist(),
                raw_rms_by_replica=np.sqrt(np.mean(raw[:, union] ** 2, axis=1)).tolist(),
                median_by_replica=np.median(values, axis=1).tolist(),
                rms_by_replica=np.sqrt(np.mean(values ** 2, axis=1)).tolist(),
                raises_by_replica=(values > 0).sum(axis=1).tolist(),
                lowers_by_replica=(values < 0).sum(axis=1).tolist(),
                at_bound_by_replica=(abs(values) == WIDTH).sum(axis=1).tolist())


def readout(raw, margin, supports, *, mode):
    if mode == "shrink_only":
        conditioned = center(raw, margin, supports, "score_support")
        values = rms_shrink(raw, conditioned, supports["union"])
    else:
        values = center(raw, margin, supports, mode)
    return values, diagnostics(values, raw, supports["union"])


READOUTS = {name: partial(readout, mode=mode)
            for name, mode in (("global_median", "global"), ("score_median", "score"),
                               ("score_support_median", "score_support"), ("rms_shrink_only", "shrink_only"))}

