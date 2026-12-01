"""Freeze model-specific weak-label crop operating points using July source-domain scores only."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from footprints import LATE_DAYS, MODELS, footprint_flags, metrics
from study import HERE, get, put


def working_points(y, s, allowed):
    cuts = sorted(np.unique(s[allowed]), reverse=True)
    rows = [(float(t), metrics(y, allowed & (s >= t))) for t in cuts]
    at80 = next((t for t, r in rows if r["recall"] is not None and r["recall"] >= .8), None)
    precise = [(r["tp"], t) for t, r in rows if r["precision"] is not None and r["precision"] >= .9]
    return dict(recall80=at80, best_recall_at_precision90=max(precise)[1] if precise else None)


def result(y, s, cut, allowed):
    return None if cut is None else metrics(y, allowed & (s >= cut))


def calibration(data):
    with np.load(data / "native_rd_crop_classification/derived/cohort.npz") as z:
        use = np.isin(z["day"], ["20200706", "20200719"])
        flags, _ = footprint_flags(z["key"][use])
        y = z["y"][use].astype(bool)
    assert len(y) == 79 and y.sum() == 72
    ok = ~flags["two_dates"]
    rows = {}
    with np.load(data / "geo_balanced_native/calibration.npz") as scores:
        for model in MODELS:
            s = scores[model]
            assert s.shape == y.shape and np.isfinite(s).all()
            rows[model] = {}
            for rule, allowed in (("image", np.ones_like(y)), ("with_footprint", ok)):
                locks = working_points(y, s, allowed)
                rows[model][rule] = dict(locks=locks, metrics={k: result(y, s, v, allowed) for k, v in locks.items()})
    put(HERE / "crop_calibration.json", dict(cal_domain_focused_for_focused_models=True, model_free=metrics(y, ok), models=rows))


def evaluate(data):
    locked = get(HERE / "crop_calibration.json")["models"]
    with np.load(data / "native_rd_crop_classification/derived/cohort.npz") as z:
        use = np.isin(z["day"], LATE_DAYS)
        flags, _ = footprint_flags(z["key"][use])
        y, day, sw = z["y"][use].astype(bool), z["day"][use], z["swath"][use]
    ok = ~flags["two_dates"]
    strict = np.load(data / "native_rd_bag_expansion/derived/far_all_training_events.npy", allow_pickle=False)[use]
    scopes = dict(all=np.ones_like(ok), outside=ok, inside=~ok, **{d:day == d for d in LATE_DAYS})
    scopes["strict_far_from_training_and_calibration"] = strict
    results = {}
    orders = {}
    with np.load(data / "geo_balanced_native/scores.npz") as scores:
        for model in MODELS:
            s = scores[model][use]
            records = {}
            for rule, allowed in (("image", np.ones_like(y)), ("with_footprint", ok)):
                masks = locked[model][rule]["locks"]
                records[rule] = {k: {scope: result(y[m], s[m], v, allowed[m]) for scope,m in scopes.items()} for k,v in masks.items()}
                posthoc = working_points(y, s, allowed)
                records[rule]["posthoc_only"] = {k:result(y,s,v,allowed) for k,v in posthoc.items()}
            calibrated = locked[model]["with_footprint"]["locks"]["recall80"]
            records["shuffled_footprint_at_same_recall80_cut"] = result(y,s,calibrated,~flags["shuffled_two_dates"])
            results[model] = records
            by_group = []
            for d,w in set(zip(day,sw)):
                m = ok & (day==d) & (sw==w)
                pairs = int(y[m].sum()*(~y[m]).sum())
                if pairs:
                    by_group.append((pairs, roc_auc_score(y[m],s[m])))
            cnt = sum(v for v,_ in by_group)
            orders[model] = dict(outside_auroc=float(roc_auc_score(y[ok],s[ok])),
                outside_same_day_swath_pairs=cnt, outside_same_day_swath_auc=sum(n*a for n,a in by_group)/cnt if cnt else None)
    put(HERE / "crop_workpoints.json", dict(only_previously_used_development_dates=True,
        model_free=metrics(y,ok), footprint_rule_per_scope={k:metrics(y[m],ok[m]) for k,m in scopes.items()},
        locks_results=results, conditioned_image_ordering=orders))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("calibrate","evaluate"))
    p.add_argument("data", type=Path)
    args=p.parse_args()
    (calibration if args.stage=="calibrate" else evaluate)(args.data)
