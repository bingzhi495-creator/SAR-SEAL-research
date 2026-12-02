"""Measure proposal coverage and strict historical ranking before and after a joint NMS."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

from replay import audit, banks, checks, curve, scene_for, snapshot, union_capacity, SCOPES


def combine(*arms):
    stacked = np.concatenate(arms)
    coords, index = np.unique(stacked[:, 1:], axis=0, return_inverse=True)
    peak = np.full(len(coords), -np.inf)
    np.maximum.at(peak, index, stacked[:, 0])
    assert np.isfinite(peak).all()
    ordered = np.argsort(-peak, kind="stable")
    return np.column_stack((peak, coords))[ordered]


def suppress(calls):
    coords = calls[:, 1:] * 20.
    near = cKDTree(coords).query_ball_point(coords, 240.)
    keep = np.ones(len(calls), bool)
    for i, adj in enumerate(near):
        if keep[i]:
            keep[[j for j in adj if j > i]] = False
    assert not cKDTree(coords[keep]).query_pairs(240.)
    return calls[keep]


def subset(data, day, values):
    path = audit.ordinary(data / "multidate_dense_control" / f"{day}_domain.npz")
    keep = np.zeros(len(values), bool)
    rc = values[:, 1:].astype(int)
    chunks = rc // 512 * 512
    with np.load(path, allow_pickle=False) as z:
        for a, b in np.unique(chunks, axis=0):
            name = f"{a}_{b}"
            if name not in z:
                continue
            indexes = np.flatnonzero((chunks[:, 0] == a) & (chunks[:, 1] == b))
            row, col = (rc[indexes] - (a, b)).T
            mask = z[name]
            inside = (row < mask.shape[0]) & (col < mask.shape[1])
            keep[indexes[inside]] = mask[row[inside], col[inside]]
    return values[keep]


def inputs(data, day, scope):
    suffix = "" if scope == "full" else "_sub"
    path = audit.ordinary(data / "paired_dense_teacher" / f"{day}{suffix}_calls.npz")
    with np.load(path, allow_pickle=False) as z:
        base, true, shuffled = (z[k] for k in ("ordinary", "aligned_teacher", "permuted_teacher"))
    original = banks(data, day, scope)["ordinary"]
    np.testing.assert_array_equal(base, original)
    path = audit.ordinary(data / "dense_polar_channels" / f"{day}_seeds_calls.npz")
    with np.load(path, allow_pickle=False) as z:
        seeds = {str(seed): z[f"aligned_{seed}"] for seed in (271, 619)}
    if scope == "sub":
        seeds = {key: subset(data, day, values) for key, values in seeds.items()}
    full = combine(base, true, shuffled, *seeds.values())
    return dict(ordinary=base, true_student=true, shuffled_student=shuffled,
                base_with_true=combine(base, true), base_with_shuffled=combine(base, shuffled),
                base_with_students=combine(base, true, shuffled), seed_271=seeds["271"], seed_619=seeds["619"],
                base_with_seeds=combine(base, *seeds.values()), union=full, union_joint_nms=suppress(full))


def run(data, project):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene
    output = {}
    for scope, (area, den) in SCOPES.items():
        plans, scenes, coverage, by_day, raw = {}, {}, {}, {}, {}
        for day in audit.DAYS:
            base_full = banks(data, day, "full")["ordinary"]
            origin = audit.origin(data, day, base_full)
            ref = audit.references(project, data, day, origin)[scope]
            proposals = inputs(data, day, scope)
            raw[day] = proposals
            for name, values in proposals.items():
                scene = scene_for(values, ref, origin)
                scenes.setdefault(name, {})[day] = scene
                obs = scene.mark(values)
                plans.setdefault(name, {})[day] = obs
                stats, choices = snapshot({day: obs}, {day: scene}, float(values[:, 0].min()))
                limit = union_capacity([choices], {day: scene})[day]
                coverage.setdefault(name, {})[day] = dict(
                    all_candidates=len(values), greedy_ship_matches=stats["tp"],
                    no_candidate_within_200m=stats["days"][day]["no_candidate"],
                    maximum_geometric_matches=limit["label_guided_matching_ceiling"])
            by_day[day] = sum(k == "ship" for k, _ in ref)
        assert sum(by_day.values()) == den
        target = (4 * den + 4)//5
        limit = int(area//1000)
        result = {}
        for name, rows in plans.items():
            endpoints = curve(rows, limit, target)
            endpoints["zero_extra"] = curve(rows, 0, target)["area"]
            report = {}
            for key, cut in endpoints.items():
                summary, _ = snapshot(rows, scenes[name], cut)
                report[key] = summary
                for day, values in summary["days"].items():
                    checks(mark_scene, scenes[name][day], raw[day][name], values["role_counts"], cut)
            result[name] = dict(coverage=coverage[name], endpoints=report)
        output[scope] = dict(ship_count=by_day, extra_budget=limit, arms=result)
    for scope, num in (("full", 153), ("sub", 31)):
        prior = output[scope]["arms"]["ordinary"]
        assert sum(v["maximum_geometric_matches"] for v in prior["coverage"].values()) == num
        assert prior["endpoints"]["area"]["tp"] == (3 if scope == "full" else 1)
    return dict(formal_confirmation_scored=False, new_training=False, frozen_threshold_scored=False, results=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.data, args.project), indent=2, allow_nan=False)+"\n", encoding="utf8")

