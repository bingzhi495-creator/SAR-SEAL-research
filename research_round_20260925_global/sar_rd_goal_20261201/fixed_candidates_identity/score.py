"""Lock July thresholds, keep the candidate bank fixed, then count all later sea reports."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
POLAR = PUBLIC / "dense_polar_channels"
sys.path.insert(0, str(POLAR))
from score_polar import EARLY, LATER, adapt, get, mark, perf, put, retained, scan, split, summaries
from assess import reference_sets


def values(data, day, bank_name):
    with np.load(data / HERE.name / f"{day}_{bank_name}.npz", allow_pickle=False) as z:
        fields = {k: z[k] for k in z.files if k != "coords"}
        return z["coords"], fields


def count(coords, scores, refs, aff, inv):
    order = np.argsort(-scores, kind="stable")
    raw = np.column_stack((scores[order], coords[order]))
    table = mark(raw, refs, aff, inv)
    assert len(table) == len(scores) and np.array_equal([s for s, tag in table], scores[order])
    return table


def calibrate(data):
    scan.geolibs()
    gathered = defaultdict(list)
    dates = {}
    for day in EARLY:
        _, entries, aff, inv = adapt.read_truth(day, data)
        joint = retained(entries, data / "dense_polar_channels" / day)
        refs = [(k, p) for k, p, r, c in joint if split(day, r, c) == "cal" and adapt.inside(r, c)]
        coords, fields = values(data, day, "full")
        for k, v in fields.items():
            gathered[k].extend(count(coords, v, refs, aff, inv))
        dates[day] = dict(area_km2=get(POLAR / f"scan_{day}.json")["area_km2"], roles=Counter(k for k, _ in refs))
    n = sum(x["roles"]["ship"] for x in dates.values())
    area = sum(x["area_km2"] for x in dates.values())
    locks, report = {}, {}
    for k, rows in gathered.items():
        rows.sort(key=lambda x: -x[0])
        t, _, _ = perf(rows, n, area)
        locks[k] = t
        report[k] = summaries(rows, n, area, t)
    original = get(POLAR / "thresholds.json")
    assert n == original["combined_ships"] and dates == original["calibration_dates"]
    assert locks["baseline"] == original["locks"]["aligned"]
    put(HERE / "thresholds.json", dict(by_day=dates, ships=n, area_km2=area, locks=locks))
    put(HERE / "calibration.json", report)


def pairwise(labels, scores):
    valid = (labels == "tp") | (labels == "explicit_nonship")
    pos = labels[valid] == "tp"
    a, b = int(pos.sum()), int((~pos).sum())
    if not a or not b:
        return None
    x, y = scores[valid][pos], scores[valid][~pos]
    ahead = int((x[:, None] > y).sum())
    tied = int((x[:, None] == y).sum())
    value = (ahead + tied / 2) / (a * b)
    ranked = rankdata(scores[valid], method="average")
    assert np.isclose(value, (ranked[pos].sum() - a * (a + 1) / 2) / (a * b), atol=1e-12, rtol=0)
    return dict(ship_higher_pairs=ahead, tied_pairs=tied, all_pairs=a * b, auc=value)


def conditional(blocks, cut):
    tags = np.concatenate([rows[v["baseline"] >= cut] for rows, v in blocks])
    out = {}
    for k in blocks[0][1]:
        scores = np.concatenate([v[k][v["baseline"] >= cut] for _, v in blocks])
        out[k] = pairwise(tags, scores)
    return dict(original_cutoff=cut, original_roles=dict(Counter(tags.tolist())), scores=out)


def original_summary(scope):
    if scope.startswith("external"):
        source = get(PUBLIC / "paired_rd_external_water/pooled.json")
        return source[scope]["models"]["position"]
    source = get(POLAR / "pooled.json")
    return source["original" if scope.endswith("nominal") else "searchable"]["models"]["aligned"]


def independently_count(marks, entry, n):
    counts = Counter()
    ap = last_tp = 0
    first80 = None
    good = entry["ranking"]["first_group_at_recall80"]
    for i, (score, role) in enumerate(marks):
        counts[role] += 1
        if i + 1 < len(marks) and score == marks[i + 1][0]:
            continue
        tp = counts["tp"]
        extra = sum(counts[k] for k in ("unmatched", "explicit_nonship", "duplicate"))
        ap += (tp - last_tp) / n * tp / max(tp + extra, 1)
        last_tp = tp
        if first80 is None and 5 * tp >= 4 * n:
            first80 = (tp, extra)
    assert np.isclose(ap, entry["ranking"]["ap_step_noninterpolated"], atol=1e-12, rtol=0)
    assert first80 == ((good["tp"], good["fp"]) if good is not None else None)


def evaluate(data):
    scan.geolibs()
    lockfile = HERE / "thresholds.json"
    locks = get(lockfile)["locks"]
    pooled = defaultdict(lambda: defaultdict(list))
    totals = defaultdict(lambda: [0, 0.])
    diag = defaultdict(dict)
    daily = {}
    for day in LATER:
        sets, aff, inv = reference_sets(day, data)
        today = {}
        for scope, (refs, area) in sets.items():
            external = scope.startswith("external")
            coords, fields = values(data, day, "external" if external else "full")
            n = sum(k == "ship" for k, _ in refs)
            totals[scope][0] += n
            totals[scope][1] += area
            items = {}
            for k, v in fields.items():
                m = count(coords, v, refs, aff, inv)
                pooled[scope][k].extend(m)
                items[k] = summaries(m, n, area, locks[k])
                independently_count(m, items[k], n)
                if k == "baseline" and scope.endswith("supported"):
                    assert np.all(v[1:] <= v[:-1])
                    diag[scope][day] = (np.array([kind for _, kind in m]), fields)
            today[scope] = dict(roles=Counter(k for k, _ in refs), area_km2=area, models=items)
        daily[day] = today
    result = {}
    for scope, arms in pooled.items():
        n, area = totals[scope]
        items = {}
        for k, rows in arms.items():
            rows.sort(key=lambda x: -x[0])
            items[k] = summaries(rows, n, area, locks[k])
            independently_count(rows, items[k], n)
        assert items["baseline"] == original_summary(scope)
        result[scope] = dict(ships=n, area_km2=area, models=items)
    for scope, day_blocks in diag.items():
        fixed_cut = original_summary(scope)["ranking"]["first_group_at_recall80"]["threshold"]
        by_day = {d: conditional([b], fixed_cut) for d, b in day_blocks.items()}
        combined = conditional(list(day_blocks.values()), fixed_cut)
        assert Counter(combined["original_roles"]) == Counter(original_summary(scope)["ranking"]["first_group_at_recall80"]["breakdown"])
        result[scope]["known_classes_in_original_80pct_bank"] = dict(per_day=by_day, pooled=combined)
    put(HERE / "results.json", dict(pooled=result, dates=daily,
        thresholds_sha256=hashlib.sha256(lockfile.read_bytes()).hexdigest(), formal_confirmation="unscored"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("calibrate", "evaluate"))
    p.add_argument("data", type=Path)
    a = p.parse_args()
    (calibrate if a.stage == "calibrate" else evaluate)(a.data)
