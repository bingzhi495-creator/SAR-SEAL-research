"""Evaluate reciprocal historical recurrence in chronological West development replay."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import numpy as np

from revisit_geometry import penalties

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
KNOWN_LOCK = PUBLIC / "west_short_cnn_scene/lock.json"
DATES = ("20200824", "20200910")
SOURCES = {"20200824": "20200724", "20200910": "20200824"}
SHIFTS = {"actual": 0., "east": 600., "west": -600.}
RULES = ("peak200", "unique50", "protected50")
SCOPES = ("full", "sub")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def earlier_only(prior, data, day, cutoff):
    if day == "20200724":
        (calls, _, domain, aff, inv), receipt = prior.archive(data, day)
        assert receipt == prior.get(prior.HERE / "second_archive.json")
    else:
        calls = prior.calls(data, day, "full")
        domain = prior.masks(data, day, "full")
        aff, inv = prior.grid(day)
    high = calls[:, 0] >= cutoff
    xy = np.column_stack(aff * (calls[high, 2] + .5, calls[high, 1] + .5))
    return xy, calls[high, 0], domain, aff, inv


def union(original):
    all_calls = np.vstack(tuple(original.values()))
    points, idx, inverse = np.unique(all_calls[:, 1:], axis=0, return_index=True, return_inverse=True)
    score = all_calls[idx, 0]
    np.testing.assert_array_equal(score[inverse], all_calls[:, 0])
    splits = np.cumsum([0, *map(len, original.values())])
    return points, score, {s: inverse[a:b] for s, a, b in zip(original, splits[:-1], splits[1:], strict=True)}


def read_day(prior, data, day, cutoff):
    historic = SOURCES[day]
    assert historic < day
    history_xy, history_scores, domain, aff, inv = earlier_only(prior, data, historic, cutoff)
    original = {s: prior.calls(data, day, s) for s in SCOPES}
    points, current, index = union(original)
    now_aff, now_inv = prior.grid(day)
    lon, lat = now_inv.transform(*(now_aff * (points[:, 1] + .5, points[:, 0] + .5)))
    x, y = inv.transform(lon, lat, direction="INVERSE")
    valid = np.logical_and.reduce([prior.coverage((x + dx, y), aff, domain)[0] for dx in SHIFTS.values()])
    table = {}
    receipt = {
        "source_date": historic, "previous_high_count": len(history_scores),
        "union_current_proposals": len(points),
        "three_positions_on_measured_history": int(valid.sum()),
        "common_high_proposals": int((valid & (current >= cutoff)).sum()),
        "arms": {},
    }
    for name, dx in SHIFTS.items():
        xy = np.column_stack((x[valid] + dx, y[valid]))
        measured, matched = penalties(xy, current[valid], history_xy, history_scores, cutoff)
        how = {}
        for rule, z in zip(RULES, measured.T, strict=True):
            raw = np.zeros(len(current))
            raw[valid] = z
            table[(rule, name)] = raw
            how[rule] = {"suppressed": int((raw > 0.).sum()),
                         "suppressed_original_high": int(((raw > 0.) & (current >= cutoff)).sum())}
        receipt["arms"][name] = dict(unique_count=int(matched.sum()), rules=how)
    return {s: (calls, {k: z[index[s]] for k, z in table.items()})
            for s, calls in original.items()}, receipt


def row_sets(r, contexts, rule, where, width):
    marked = {}
    for day, (graph, proposals, fields) in contexts.items():
        calls = proposals.copy()
        if rule != "original":
            calls[:, 0] -= width * fields[(rule, where)]
        rows = graph.mark(calls)
        assert len(rows) == len(calls)
        marked[day] = rows
    return r.engine.rank_inputs(marked)


def summarize(r, cfar, scope, by_day, n, area, fixed):
    s = r.engine.earlier_score
    report = {}
    methods = [("original", "actual", 0.), *((rule, side, w) for rule in RULES for side in SHIFTS
                                                for w in (1., .5))]
    for rule, side, width in methods:
        rows = row_sets(r, by_day, rule, side, width)
        best = s.summarize(rows, n, area)
        _, match = cfar.prefix_metrics(rows, ceil(.8 * n))
        key = f"{rule}__{side}__{width:g}"
        report[key] = {"frozen_high": s.snapshot(rows, fixed["frozen_high"], n, area),
                       "frozen_strict": s.snapshot(rows, fixed["frozen_strict"], n, area),
                       "same80_retrospective": s.snapshot(rows, match, n, area),
                       "area_retrospective": s.snapshot(rows, best["area"], n, area),
                       "area_precision90_retrospective": s.snapshot(rows, best["area_precision90"], n, area)}
    roles = {}
    for day, (graph, proposals, fields) in by_day.items():
        row = Counter()
        drop = {f"{rule}__{where}": Counter() for rule in RULES for where in SHIFTS}
        for value, role, _, i in graph.mark(proposals):
            if value >= fixed["frozen_high"]:
                row[role] += 1
                for (rule, where), z in fields.items():
                    if z[i] > 0:
                        drop[f"{rule}__{where}"][role] += 1
        roles[day] = {"before_suppression": dict(row), "receives_penalty": {k: dict(x) for k, x in drop.items()}}
    return {"scope": scope, "reference_ships": n, "area_km2": area, "runs": report,
            "original_high_roles": roles}


def run(project, data, out):
    t0 = time.perf_counter()
    sys.path[:0] = [str(project / s) for s in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    raw_lock = json.loads(KNOWN_LOCK.read_bytes())["arms"]["original"]
    fixed = {"frozen_high": raw_lock["high"]["point"]["threshold"],
             "frozen_strict": raw_lock["strict"]["point"]["threshold"]}
    # Older history helpers use flat module names also used by the new scorer.
    initial = set(sys.modules)
    paths = sys.path[:]
    prior = SimpleNamespace(**runpy.run_path(str(PUBLIC / "older_rd_candidate_replay/replay.py")))
    geometry = {d: read_day(prior, data, d, fixed["frozen_high"]) for d in DATES}
    sys.path[:] = paths
    for name in set(sys.modules) - initial:
        source = getattr(sys.modules[name], "__file__", None)
        if source and any(Path(source).is_relative_to(root) for root in (PUBLIC, project)):
            del sys.modules[name]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    assert fixed["frozen_high"] == r.CUT
    lock = {"protocol_sha256": digest(HERE / "PROTOCOL_ZH.md"),
            "prior_july_thresholds_sha256": digest(KNOWN_LOCK), "thresholds": fixed,
            "dates": {d: e for d, (_, e) in geometry.items()}, "fitted_parameters": False,
            "current_reference_read_before_lock": False, "formal_confirmation_scored": False}
    lock_path = out / "lock.json"
    r.engine.save(lock_path, lock)
    records = {}
    for scope, (area, n) in r.engine.SCOPES.items():
        frames = {}
        for day, (full, _) in geometry.items():
            calls, fields = full[scope]
            np.testing.assert_array_equal(calls, r.engine.original(data, day, scope))
            graph, _, _ = cfar.attach(r, data, project, day, scope, (calls, calls, None), False)
            frames[day] = graph, calls, fields
        records[scope] = summarize(r, cfar, scope, frames, n, area, fixed)
    base = records["full"]["runs"]["original__actual__0"]["frozen_high"]
    assert (base["tp"], base["fp"]) == (136, 631)
    for name, x in records["full"]["runs"].items():
        print(name, [[z["tp"], z["fp"]] if z else None for z in x.values()], flush=True)
    r.engine.save(out / "results.json", {"scopes": records, "lock_sha256": digest(lock_path),
                                        "formal_confirmation_scored": False})
    print(f"Elapsed {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.verify:
        names = ("lock.json", "results.json")
        with TemporaryDirectory(prefix="verify_causal_unique_revisit_") as stage:
            copy = Path(stage)
            run(a.project, a.data, copy)
            assert all((copy / n).read_bytes() == (HERE / n).read_bytes() for n in names)
        (HERE / "verification.json").write_text(json.dumps({
            "byte_exact": {n: digest(HERE / n) for n in names},
            "formal_confirmation_scored": False}, indent=2) + "\n", encoding="utf-8")
    else:
        assert not (HERE / "lock.json").exists()
        run(a.project, a.data, HERE)
