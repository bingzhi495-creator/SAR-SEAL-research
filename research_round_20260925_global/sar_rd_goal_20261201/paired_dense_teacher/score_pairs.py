"""Score paired dense supervision with the original geographic and independent matching checks."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from train import HERE, ARMS, source
from assess import mark, perf, reference_sets, summaries


def calibrate(data):
    source.prior.scan.geolibs()
    rows = defaultdict(list)
    totals = {}
    for day in source.EARLY:
        _, entries, aff, inv = source.adapt.read_truth(day, data)
        retained = source.retained(entries, data / "dense_polar_channels" / day)
        refs = [(role, p) for role,p,r,c in retained
                if source.split(day,r,c)=="cal" and source.adapt.inside(r,c)]
        area = source.get(HERE / f"scan_{day}.json")["area_km2"]
        totals[day] = dict(roles=Counter(k for k,_ in refs), area_km2=area)
        with np.load(data / HERE.name / f"{day}_calls.npz") as f:
            for arm in ARMS:
                rows[arm].extend(mark(f[arm], refs, aff, inv))
    n = sum(v["roles"]["ship"] for v in totals.values())
    area = sum(v["area_km2"] for v in totals.values())
    previous = source.get(source.BASE / "thresholds.json")
    assert totals == previous["calibration_dates"] and n == previous["combined_ships"]
    locks, results = {}, {}
    for arm, values in rows.items():
        values.sort(key=lambda item: -item[0])
        locks[arm], _, _ = perf(values,n,area)
        results[arm] = summaries(values,n,area,locks[arm])
    assert locks["ordinary"] == previous["locks"]["aligned"]
    source.put(HERE / "calibration.json", results)
    source.put(HERE / "thresholds.json", dict(locks=locks, by_day=totals, ships=n, area_km2=area))


def evaluate(data):
    source.prior.scan.geolibs()
    locks = source.get(HERE / "thresholds.json")["locks"]
    stacked = defaultdict(lambda: defaultdict(list))
    totals = defaultdict(lambda: [0, 0.])
    verified = 0
    for day in source.LATER:
        scopes, aff, inv = reference_sets(day,data)
        old = source.get(source.BASE / f"scores_{day}.json")["models"]["aligned"]
        scan = source.get(HERE / f"scan_{day}.json")
        records = {}
        for scope, (events,area) in scopes.items():
            n = sum(role=="ship" for role,_ in events)
            is_external = scope.startswith("external")
            if scope.endswith("supported"):
                assert abs(area-scan["isolated_area_km2" if is_external else "area_km2"])<1e-8
            totals[scope][0] += n
            totals[scope][1] += area
            models = {}
            suffix = "_sub" if is_external else ""
            with np.load(data/HERE.name/f"{day}{suffix}_calls.npz") as calls:
                for arm in ARMS:
                    rows = mark(calls[arm],events,aff,inv)
                    stacked[scope][arm].extend(rows)
                    models[arm] = summaries(rows,n,area,locks[arm])
                    if arm=="ordinary" and not is_external:
                        assert models[arm]==old["searchable" if scope=="full_supported" else "original"]
                    verified += 1
            records[scope] = dict(roles=Counter(k for k,_ in events), area_km2=area, models=models)
        source.put(HERE/f"scores_{day}.json",records)
    pooled = {}
    for scope,(n,area) in totals.items():
        models = {arm:summaries(sorted(rows,key=lambda x:-x[0]),n,area,locks[arm])
                  for arm,rows in stacked[scope].items()}
        pooled[scope] = dict(ships=n, area_km2=area, models=models)
    source.put(HERE/"pooled.json",pooled)
    source.put(HERE/"score_checks.json",dict(two_independent_matchers_checked_date_arm_scopes=verified,
                                           baseline_reproduced_on_full_nominal_and_supported_dates=True))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("calibrate","evaluate"))
    p.add_argument("data", type=Path)
    a=p.parse_args()
    (calibrate if a.stage=="calibrate" else evaluate)(a.data)
