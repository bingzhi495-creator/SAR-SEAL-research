"""Fit July-only context heads, lock thresholds, and replay the same ground matcher."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, log_expit

from context_grid import HERE, stratified_shuffle

sys.path.insert(0, str(HERE.parent/"within_scene_context"))
from context import EARLY, LATE, bank, permutation
from fit import selected


REQUESTS = {"strict": .15, "support": .025}
ARMS = ("center", "coverage", "context", "null271", "null619")
COLUMNS = {"center": 1, "coverage": 3}


def put(name, value):
    (HERE/name).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf8")


def views(src, arm, ok, day, scope):
    x = src["x"].copy()
    if arm.startswith("null"):
        order, _ = stratified_shuffle(x, ok, day, scope, int(arm[4:]), permutation)
        x[:,3:] = x[order,3:]
    return x


def matrix(raw, loc, scale, arm):
    z = (raw-loc)/scale
    z[:, COLUMNS.get(arm, 7):] = 0.
    return z


def train(data, project):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path.insert(0, str(HERE.parent/"peak_aligned_identity"))
    cache = data/HERE.name
    chosen = {d: selected(data, d) for d in EARLY}
    fit, summary = {}, {}
    for preset, limit in REQUESTS.items():
        roles, matrices, cases = [], {a: [] for a in ARMS}, {}
        for day in EARLY:
            idx, y = chosen[day]
            with np.load(cache/f"{day}_train_input.npz", allow_pickle=False) as z:
                ok = (z["x"][:,1:3] >= limit).all(axis=1)
                rows = idx[ok[idx]]
                subset = y[ok[idx]]
                roles.append(subset)
                cases[day] = {"ship": int(subset.sum()), "nonship": int((~subset).sum())}
                for arm in ARMS:
                    matrices[arm].append(views(z, arm, ok, day, "train")[rows])
        y = np.concatenate(roles)
        x = np.vstack(matrices["context"])
        loc, scale = x.mean(0), np.maximum(x.std(0), .05)
        fit[f"{preset}_loc"], fit[f"{preset}_scale"] = loc, scale
        weights = np.where(y, .5 / y.sum(), .5 / (~y).sum())
        for arm in ARMS:
            z = matrix(np.vstack(matrices[arm]), loc, scale, arm)
            w = np.zeros(z.shape[1]+1)
            for _ in range(160):
                residual = (expit(z @ w[:-1] + w[-1])-y)*weights
                w[:-1] -= .15 * (z.T @ residual + .01 * w[:-1])
                w[-1] -= .15 * residual.sum()
            fit[f"{preset}_{arm}"] = w
        summary[preset] = dict(coverage=limit, training_roles=cases, parameters_each=8,
                               updates=160, loss="class-balanced binary logistic with L2")
    np.savez(cache/"heads.npz", **fit)
    put("training.json", summary)
    print(summary, flush=True)


def grade(data, project, stage):
    # Reuse the previous within-pass study's two independently checked reference matchers.
    module_path = HERE.parent/"within_scene_context"/"assess_context.py"
    spec = importlib.util.spec_from_file_location("existing_assess_context", module_path)
    shared = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shared)
    shared.HERE = HERE
    shared.ARMS = (*ARMS, *(f"support_{a}" for a in ARMS))
    shared.out = put

    late = stage == "late"
    cache = data/HERE.name
    support = {}
    with np.load(cache/"heads.npz", allow_pickle=False) as heads:
        for day in (LATE if late else EARLY):
            for scope in (("full", "sub") if late else ("cal",)):
                orig = bank(data, day, scope)
                output = {"base": orig}
                with np.load(cache/f"{day}_{scope}_input.npz", allow_pickle=False) as z:
                    np.testing.assert_array_equal(orig[:,0], z["x"][:,0])
                    for preset, limit in REQUESTS.items():
                        ok = (z["x"][:,1:3] >= limit).all(axis=1)
                        support.setdefault(day, {}).setdefault(scope, {})[preset] = int(ok.sum())
                        for arm in ARMS:
                            x = views(z, arm, ok, day, scope)[ok]
                            x = matrix(x, heads[f"{preset}_loc"], heads[f"{preset}_scale"], arm)
                            coef = heads[f"{preset}_{arm}"]
                            calls = orig.copy()
                            calls[ok,0] += log_expit(x @ coef[:-1] + coef[-1])
                            np.testing.assert_array_equal(calls[~ok], orig[~ok])
                            assert np.all(calls[:,0] <= orig[:,0])
                            name = arm if preset == "strict" else f"support_{arm}"
                            output[name] = calls[np.argsort(-calls[:,0], kind="stable")]
                np.savez_compressed(cache/f"{day}_{scope}_scores.npz", **output)
    put(f"support_{stage}.json", support)
    # The shared reporter compares its old, published base to this base in both scopes.
    shared.main(data, project, stage)
    if late:
        common_cutoff(data, project)


def common_cutoff(data, project):
    from assess import mark
    from score_ground import metrics

    threshold = json.loads((HERE/"thresholds.json").read_bytes())["locks"]["base"]["cal_recall80"]
    lock_sha = hashlib.sha256((HERE/"thresholds.json").read_bytes()).hexdigest()
    counts, report = {}, {}
    for day in LATE:
        import assess
        from grid import common
        from train_scan import retained
        cases, aff, inv = assess.reference_sets(day,data)
        previous, area = cases["full_supported"]
        forward = common(day)[-2]
        pts = []
        for role, (a,b,c) in previous:
            lon,lat = np.rad2deg([np.arctan2(b,a), np.arctan2(c,np.hypot(a,b))])
            col,row = np.floor((~aff)*forward.transform(lon,lat)).astype(int)
            pts.append((role, np.asarray([a,b,c]), row, col))
        checked = [(role,p) for role,p,_,_ in retained(pts,data/"dense_polar_channels"/day)]
        actual = json.loads((HERE.parent/"dense_polar_channels"/f"grid_{day}.json").read_bytes())
        cases["full_supported"] = (checked, actual["area_km2"])
        report[day] = {}
        for scope, key in (("full", "full_supported"), ("sub", "external_supported")):
            refs, area = cases[key]
            n = sum(k=="ship" for k,_ in refs)
            bucket = counts.setdefault(scope, [0, 0., {}])
            bucket[0] += n
            bucket[1] += area
            report[day][scope] = {}
            with np.load(data/HERE.name/f"{day}_{scope}_scores.npz", allow_pickle=False) as output:
                for arm in output.files:
                    vals = mark(output[arm], refs, aff, inv)
                    counter = Counter(k for s,k in vals if s >= threshold)
                    bucket[2].setdefault(arm, Counter()).update(counter)
                    report[day][scope][arm] = metrics(counter,n,area,threshold)
    pooled = {scope: {arm: metrics(c,n,area,threshold) for arm,c in items.items()}
              for scope,(n,area,items) in counts.items()}
    assert (pooled["full"]["base"]["tp"],pooled["full"]["base"]["fp"]) == (136,631)
    assert (pooled["sub"]["base"]["tp"],pooled["sub"]["base"]["fp"]) == (27,59)
    assert hashlib.sha256((HERE/"thresholds.json").read_bytes()).hexdigest() == lock_sha
    put("common_cutoff.json", dict(threshold=threshold, lock_sha256=lock_sha, daily=report, pooled=pooled))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "cal", "late"))
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    if args.stage == "train":
        train(args.data, args.project)
    else:
        grade(args.data, args.project, args.stage)
