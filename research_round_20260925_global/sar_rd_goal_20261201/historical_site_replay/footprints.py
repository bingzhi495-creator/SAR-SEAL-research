"""Evaluate geographical context from published chip corners, without a current object location."""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree

from study import HERE, ROOT, HISTORY, catalogue, get, put, veto

LATE_DAYS = ("20200724", "20200824", "20200910")
MODELS = ("focused_single_uniform", "focused_expanded_uniform", "rd_single_uniform", "rd_expanded_uniform")


def in_convex_quad(corners, xy):
    edge = np.roll(corners, -1, axis=0) - corners
    delta = xy[:, None, :] - corners[None, :, :]
    crosses = edge[:, 0]*delta[:, :, 1] - edge[:, 1]*delta[:, :, 0]
    return np.all(crosses >= 0, axis=1) | np.all(crosses <= 0, axis=1)


def footprint_flags_from_paths(paths):
    history, inventory = catalogue()
    xyz = history[0].data
    xy = np.rad2deg(np.column_stack((np.arctan2(xyz[:, 1], xyz[:, 0]), np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])))))
    at_site = veto(history, xyz)
    tree = STRtree([Point(v) for v in xy])
    output = {arm: [] for arm in ("two_dates", "shuffled_two_dates")}
    for path in paths:
        root = ET.parse(path).getroot()
        date = root.findtext("SARData/SARProduct").split("_")[5][:8]
        if len(date) != 8 or not date.isdigit() or date <= max(HISTORY):
            raise ValueError("The chip must postdate all five catalogue acquisitions.")
        corners = root.find("ProcessingData/Corner_Coord")
        pts = np.column_stack([np.fromstring(corners.findtext(k), sep=" ") for k in ("Longitude", "Latitude")])
        poly = Polygon(pts)
        assert pts.shape == (4, 2) and poly.is_valid and abs(poly.area - poly.convex_hull.area) < 1.e-12
        idx = tree.query(poly, predicate="covers")
        assert set(idx) == set(np.flatnonzero(in_convex_quad(pts, xy)))
        for arm, flags in output.items():
            flags.append(at_site[arm][idx].any())
    return {k: np.asarray(v) for k, v in output.items()}, inventory


def footprint_flags(keys):
    label_dir = ROOT / "intake_local/full_labels/train"
    return footprint_flags_from_paths([label_dir / f"DB_OPENSAR_VD_{k}.xml" for k in keys])


def metrics(y, pred):
    tp = int(np.sum(y & pred))
    fp = int(np.sum(~y & pred))
    return dict(ships=int(y.sum()), nonships=int((~y).sum()), tp=tp, fp=fp,
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/int(y.sum()) if y.any() else None)


def run(data):
    cache = data / "geo_balanced_native"
    with np.load(data / "native_rd_crop_classification/derived/cohort.npz") as z:
        late = np.isin(z["day"], LATE_DAYS)
        days, keys = z["day"][late], z["key"][late]
        flags, inventory = footprint_flags(keys)
        truths = z["y"][late].astype(bool)
    assert truths.sum() == 102 and len(truths) == 154 and len(set(keys)) == len(keys)
    thresholds = get(HERE.parent / "geo_balanced_native/thresholds.json")
    with np.load(cache / "scores.npz") as scores:
        preds = {name: scores[name][late] >= thresholds[name] for name in MODELS}
    preds["all_chips_positive"] = np.ones(len(truths), dtype=bool)
    masks = dict(combined=np.ones(len(keys), dtype=bool), outside_historical_footprints=~flags["two_dates"],
                 inside_historical_footprints=flags["two_dates"], **{d: days == d for d in LATE_DAYS})
    results = {}
    for scope, selected in masks.items():
        rec = {}
        for model, pred in preds.items():
            rec[model] = dict(ordinary=metrics(truths[selected], pred[selected]))
            for name, drop in flags.items():
                rec[model][name] = metrics(truths[selected], pred[selected] & ~drop[selected])
        results[scope] = rec
    put(HERE / "footprints.json", dict(no_current_target_coordinate_used=True, geometry_checked_two_ways=True,
        early_events=inventory["events"], thresholds={k: thresholds[k] for k in MODELS}, results=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    run(p.parse_args().data)
