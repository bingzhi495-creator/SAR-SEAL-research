"""Apply a radial-matched sector reliability gate at the unchanged operating point."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ARMS = ("sector", "interleaved", "pooled")
QUANTILES = (.1, .25, .5, .75)


def load(relative):
    return SimpleNamespace(**runpy.run_path(str(PUBLIC / relative)))


def write(path, data):
    with path.open("x", encoding="utf-8") as out:
        out.write(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stencil():
    y, x = np.mgrid[-12:13, -12:13]
    xy = np.column_stack((y.ravel(), x.ravel()))
    squared = (xy ** 2).sum(1)
    angle = (np.arctan2(xy[:, 0], xy[:, 1]) + np.pi / 8) % np.pi
    order = np.floor(angle / (np.pi / 4)).astype(int) % 4
    groups = []
    for radius in np.unique(squared[(squared >= 36) & (squared <= 144)]):
        sector = [xy[(squared == radius) & (order == k)] for k in range(4)]
        count = min(map(len, sector))
        groups.extend(zip(*(points[:count] for points in sector), strict=True))
    groups = np.asarray(groups)
    center = xy[(abs(xy) <= 1).all(1)]
    assert groups.shape == (20, 4, 2)
    assert len(np.unique(groups.reshape(-1, 2), axis=0)) == 80
    assert ((groups ** 2).sum(2) == (groups[:, :1] ** 2).sum(2)).all()
    return groups, center


STENCIL, CENTER = stencil()
XY = np.vstack((STENCIL.reshape(-1, 2), CENTER))
SHUFFLE = (np.arange(4)[None, :] + np.arange(len(STENCIL))[:, None]) % 4


def contrast(power, valid):
    if valid[-9:].sum() < 5:
        return [np.nan] * 3
    complete = valid[:-9].reshape(-1, 4).all(1)
    if complete.sum() < 10:
        return [np.nan] * 3
    center = np.quantile(power[:, -9:][:, valid[-9:]], .75, axis=1)
    bank = power[:, :-9].reshape(2, -1, 4)
    clean = bank[:, complete]
    alternate = bank[:, np.arange(len(STENCIL))[:, None], SHUFFLE][:, complete]
    flat = clean.reshape(2, -1)
    median = np.median(flat, axis=1)
    scale = np.maximum(np.median(abs(flat - median[:, None]), axis=1) * 1.4826, .05)
    bg = (np.median(clean, axis=1).max(1), np.median(alternate, axis=1).max(1), median)
    return [float(np.min((center - level) / scale)) for level in bg]


def observe(r, calls, pick, data, day, early):
    observed = np.full((len(calls), len(ARMS)), np.nan)
    points = calls[:, 1:].astype(int)
    np.testing.assert_array_equal(points, calls[:, 1:])
    groups = defaultdict(list)
    for row in np.flatnonzero(pick):
        groups[tuple(points[row] // 512 * 512)].append(row)
    for (top, left), rows in groups.items():
        source = r.engine.audit.ordinary(data / "dense_polar_channels" / day / f"{top}_{left}.npz")
        with np.load(source, allow_pickle=False) as z:
            pixels = np.stack((z["vh"], z["vv"]))
            domain = z["domain"]
            offset = z["offset"]
            sr, sc, height, width = z["core"]
        np.testing.assert_array_equal(np.asarray(offset) + [sr, sc], [top, left])
        for row in rows:
            physical = points[row] + XY
            local = physical - offset
            ix = local.clip(0, np.asarray(domain.shape) - 1)
            yy, xx = ix.T
            valid = (local == ix).all(1)
            valid &= ((physical >= (top, left)) & (physical < (top+height, left+width))).all(1)
            if early:
                inner = physical - (top, left)
                valid &= ((inner >= 32) & (inner < 480)).all(1)
            values = pixels[:, yy, xx]
            valid &= np.isfinite(values).all(0) & domain[yy, xx]
            observed[row] = contrast(values, valid)
    return observed


def selected_ids(graph, mask):
    return maximum_bipartite_matching(graph[mask], perm_type="row") >= 0


def construct(src, project, data, dates, early):
    result = {}
    for day in dates:
        calls = src.r.engine.original(data, day, "full")
        rowhash = sha256(np.asarray(calls, dtype="<f8").tobytes()).hexdigest()
        if rowhash != src.anchor["candidate_sha256"][f"{day}/full"]:
            raise ValueError(f"Original candidate roster changed {day}.")
        cut = src.anchor["high_score_threshold"]
        old = calls[:, 0] >= cut
        band = old & (calls[:, 0] - 1 < cut)
        values = observe(src.r, calls, band, data, day, early)
        _, graph, roles = src.edit.scene_data(src.cfar, src.r, data, project, day, "full", calls)
        parent_ids = selected_ids(graph, old)
        model = src.edit.Chamber(calls[:, 0], graph, roles, band, cut)
        result[day] = dict(model=model, roster=rowhash, graph=graph, old=old, parent_ids=parent_ids,
                           values=values, candidates_measured=int(band.sum()))
        print(day, len(calls), int(parent_ids.sum()), int(band.sum()), int(np.isfinite(values[:, 0]).sum()),
              flush=True)
    return result


def report(metrics, frames, arm, gate):
    out = {}
    for day, row in frames.items():
        values = row["values"][:, arm]
        rejected = (values < gate) if gate is not None else np.zeros(len(values), dtype=bool)
        keep = row["old"] & ~rejected
        report = metrics.details(row["model"], keep)
        role = row["model"].role
        report.update(removed=int(rejected.sum()),
                      removed_known=int((rejected & (role == "explicit_nonship")).sum()),
                      preserved_parent_ids=int(selected_ids(row["graph"][:, row["parent_ids"]], keep).sum()))
        out[day] = report
    return out


def summed(records, name):
    return sum(v[name] for v in records.values())


def calibrate(metrics, frames):
    baseline = report(metrics, frames, 0, None)
    assert tuple(v["matched"] for v in baseline.values()) == (22, 49)
    rules, all_reports = {}, {}
    for i, arm in enumerate(ARMS):
        data = np.concatenate([v["values"][:, i] for v in frames.values()])
        q = dict(zip(map(str, QUANTILES), np.quantile(data[np.isfinite(data)], QUANTILES).tolist(), strict=True))
        tests = {k: report(metrics, frames, i, gate) for k, gate in q.items()}
        passing = [k for k, attempt in tests.items()
                   if all(row["preserved_parent_ids"] == baseline[day]["matched"] for day, row in attempt.items())
                   and summed(attempt, "removed_known") >= 1
                   and summed(attempt, "counted_extra") < summed(baseline, "counted_extra")]
        chosen = min(passing, key=lambda k: (summed(tests[k], "known_nonship"),
                     summed(tests[k], "counted_extra"), summed(tests[k], "removed"), q[k]), default=None)
        rules[arm] = dict(q=q, chosen=chosen)
        all_reports[arm] = dict(quantiles=tests, locked=baseline if chosen is None else tests[chosen])
        print(arm, rules[arm], flush=True)
    return dict(baseline=baseline, rules=rules, arms=all_reports)


def coverage(frames):
    return {day: dict(candidates=len(row["old"]), candidate_sha256=row["roster"], baseline=int(row["old"].sum()),
                      queried=row["candidates_measured"], common=int(np.isfinite(row["values"][:, 0]).sum()),
                      reference=row["graph"].shape[1]) for day, row in frames.items()}


def run(project, data, lock, result):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / k) for k in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    metrics = load("west_band_two_gate_replay/study.py")
    anchor_path = PUBLIC / "west_annotation_priority" / "lock.json"
    src = SimpleNamespace(r=load("rd_native_spectral_filter/rd_filter.py"),
                          edit=load("west_residual_edit_budget/study.py"),
                          cfar=load("west_joshi_rd_cfar_baseline/cfar.py"),
                          anchor=json.loads(anchor_path.read_bytes()))
    early = construct(src, project, data, metrics.EARLY, True)
    plan = calibrate(metrics, early)
    write(lock, dict(plan=plan, early=coverage(early), protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"),
                     baseline_source_sha256=digest(anchor_path), late_accessed_before_lock=False))
    rules = json.loads(lock.read_bytes())["plan"]["rules"]
    late = construct(src, project, data, metrics.LATE, False)
    baseline = report(metrics, late, 0, None)
    assert summed(baseline, "matched") == 136 and summed(baseline, "counted_extra") == 631
    records = {}
    for i, (arm, rule) in enumerate(rules.items()):
        index = ARMS.index(arm)
        results = {name: report(metrics, late, index, value) for name, value in rule["q"].items()}
        records[arm] = dict(locked=baseline if rule["chosen"] is None else results[rule["chosen"]],
                            sensitivity=results)
    write(result, dict(coverage=coverage(late), baseline=baseline, arms=records, lock_sha256=digest(lock),
                       network_bytes=0, formally_scored_area_km2=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "data", "lock", "result"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.project, args.data, args.lock, args.result)


if __name__ == "__main__":
    main()
