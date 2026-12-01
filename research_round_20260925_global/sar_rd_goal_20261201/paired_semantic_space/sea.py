"""Lock each detector on July only and independently verify its historical development scores."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "focused_identity_full_sea"))
from assessment import EARLY, LATER, POLAR, adapt, get, mark, perf, put, reference_sets, report, retained, scan, split

MODELS = ("baseline", "focused_only", "paired", "same_class_shuffle", "date_shuffle")


def rank(data, day, bank, refs, aff, inv):
    with np.load(data / HERE.name / f"{day}_{bank}.npz") as z:
        coords, complete = z["coords"], z["complete"]
        for arm in MODELS:
            s = z[arm]
            order = np.argsort(-s, kind="stable")
            marks = mark(np.column_stack([s[order], coords[order]]), refs, aff, inv)
            yield arm, [(value, role, bool(ok)) for (value, role), ok in zip(marks, complete[order])]


def calibrate(data):
    union = defaultdict(list)
    by_day = {}
    for day in EARLY:
        _, entries, aff, inv = adapt.read_truth(day, data)
        usable = retained(entries, data / "dense_polar_channels" / day)
        refs = [(k, p) for k, p, r, c in usable if split(day, r, c) == "cal" and adapt.inside(r, c)]
        area = get(POLAR / f"scan_{day}.json")["area_km2"]
        by_day[day] = dict(roles=Counter(k for k, _ in refs), area_km2=area)
        for arm, rows in rank(data, day, "full", refs, aff, inv):
            union[arm].extend(rows)
    ships = sum(day["roles"]["ship"] for day in by_day.values())
    area = sum(day["area_km2"] for day in by_day.values())
    locks = {}
    for arm, rows in union.items():
        ordered = sorted([(v, k) for v, k, _ in rows], key=lambda r: -r[0])
        locks[arm], _, _ = perf(ordered, ships, area)
        report(rows, ships, area, locks[arm])
    assert ships == 88 and locks["baseline"] == get(POLAR / "thresholds.json")["locks"]["aligned"]
    put(HERE / "thresholds.json", dict(ships=ships, area_km2=area, dates=by_day, locks=locks))


def evaluate(data):
    lock_file = HERE / "thresholds.json"
    locks = get(lock_file)["locks"]
    totals = defaultdict(lambda: [0, 0.])
    union = defaultdict(lambda: defaultdict(list))
    daily = {}
    for day in LATER:
        daily[day] = {}
        scopes, aff, inv = reference_sets(day, data)
        for scope, (refs, area) in scopes.items():
            ships = sum(k == "ship" for k, _ in refs)
            totals[scope][0] += ships
            totals[scope][1] += area
            stage = "external" if scope.startswith("external") else "full"
            results = {}
            for arm, rows in rank(data, day, stage, refs, aff, inv):
                union[scope][arm].extend(rows)
                results[arm] = report(rows, ships, area, locks[arm])
            daily[day][scope] = dict(ships=ships, area_km2=area, models=results)
    pooled = {}
    earlier = get(HERE.parent / "focused_identity_full_sea/pooled_vh.json")
    for scope, arms in union.items():
        ships, area = totals[scope]
        results = {a: report(rows, ships, area, locks[a]) for a, rows in arms.items()}
        assert results["baseline"] == earlier[scope]["models"]["baseline"]
        pooled[scope] = dict(ships=ships, area_km2=area, models=results)
    put(HERE / "sea_results.json", dict(locks_sha256=hashlib.sha256(lock_file.read_bytes()).hexdigest(),
        two_independent_spatial_role_calculations=True, independent_tied_score_metrics=True,
        prior_baseline_reproduced_all_four_scopes=True, formal_confirmation_scored=False,
        by_date=daily, pooled=pooled))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("calibrate", "evaluate"))
    p.add_argument("data", type=Path)
    a = p.parse_args()
    scan.geolibs()
    (calibrate if a.stage == "calibrate" else evaluate)(a.data)
