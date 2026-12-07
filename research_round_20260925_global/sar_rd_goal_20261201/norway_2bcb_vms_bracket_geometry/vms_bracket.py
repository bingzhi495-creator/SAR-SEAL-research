"""Measure independent bracket and historical interpolation errors without storing tracks."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO, TextIOWrapper
import json
import os
from pathlib import Path
import runpy
from zipfile import ZipFile

import numpy as np
from pyproj import Geod
import requests
from shapely.geometry import Point
from shapely.prepared import prep

HERE = Path(__file__).resolve().parent
PUBLIC = Path(os.environ.get("SAR_RD_PUBLIC", HERE.parent))
PRIOR = PUBLIC / "norway_2bcb_vms_native_join"
NATIVE = PUBLIC / "norway_2bcb_love_surface_geometry" / "receipt.json"
GEOD = Geod(ellps="WGS84")
MPS_PER_KNOT = 1852. / 3600
VMS_KNOT_SCALE = .1 * MPS_PER_KNOT
SPEEDS_KNOT = (5, 15, 25)
SPAN_BOUNDS = (900, 1800, 3600, 7200)


@dataclass(frozen=True)
class Fix:
    utc: datetime
    position: tuple
    speed_field: float | None
    heading: float | None


def distance(a, b):
    return GEOD.inv(*a, *b)[2]


def bracket(fixes, t):
    values = sorted(fixes, key=lambda x: x.utc)
    i = bisect_left([x.utc for x in values], t)
    if i == 0 or i == len(values) or values[i].utc == t:
        return None
    return values[i-1], values[i]


def straight(a, b, t):
    elapsed = (t-a.utc).total_seconds()
    duration = (b.utc-a.utc).total_seconds()
    angle, _, length = GEOD.inv(*a.position, *b.position)
    return GEOD.fwd(*a.position, angle, length * elapsed/duration)[:2]


def compare(a, b, t, masks=None):
    center = straight(a, b, t)
    elapsed = [(t-a.utc).total_seconds(), (b.utc-t).total_seconds()]
    results = {"endpoint_gap_seconds": elapsed, "endpoints_m_apart": distance(a.position, b.position)}
    models = {"geodesic_interpolation": center}
    for name, fix, dt in zip(("from_before", "back_from_after"), (a, b), (elapsed[0], -elapsed[1]), strict=True):
        if fix.speed_field is not None and fix.heading is not None:
            models[name] = GEOD.fwd(*fix.position, fix.heading, dt*fix.speed_field*VMS_KNOT_SCALE)[:2]
    separation = max(distance(x, y) for x in models.values() for y in models.values())
    for speed in SPEEDS_KNOT:
        radii = [speed * MPS_PER_KNOT * t for t in elapsed]
        compatible = sum(radii) >= results["endpoints_m_apart"]
        # The triangle inequality makes this a safe outer radius about the
        # linear interpolation point. It may overstate the intersection.
        upper = min(r + distance(center, f.position) for r, f in zip(radii, (a, b), strict=True))
        results[f"model_{speed}kt"] = dict(compatible=compatible, safe_outside_radius_m=upper if compatible else None)
    results["n_models"] = len(models)
    results["maximum_pairwise_model_separation_m"] = separation
    if masks:
        results["predictions_inside"] = {name: sum(mask.covers(Point(p)) for p in models.values())
                                        for name, mask in masks.items()}
        results["endpoints_inside"] = {name: sum(mask.covers(Point(x.position)) for x in (a, b))
                                      for name, mask in masks.items()}
    return results


def optional_float(row, field, lower, upper):
    try:
        x = float(row[field].replace(",", "."))
        return x if lower <= x <= upper else None
    except (AttributeError, ValueError):
        return None


def collect(archive, source):
    counts = Counter()
    groups = defaultdict(list)
    seen = set()
    conflicts = Counter()
    original_fields = ()
    with ZipFile(BytesIO(archive)) as z:
        entry, = z.infolist()
        assert entry.filename == "VMS_2019.csv" and entry.file_size < 650_000_000
        with z.open(entry) as raw, TextIOWrapper(raw, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, delimiter=";")
            original_fields = tuple(x for x in ("Fart", "Kurs", "Tidspunkt (UTC)") if x in reader.fieldnames)
            assert len(original_fields) == 3
            for row in reader:
                counts["annual_rows"] += 1
                if not row["Tidspunkt (UTC)"].startswith(source["DAY"]):
                    continue
                counts["target_day_rows"] += 1
                if row["Meldingstype (kode)"] != "POS":
                    continue
                lon = optional_float(row, "Lengdegrad", -180, 180)
                lat = optional_float(row, "Breddegrad", -90, 90)
                try:
                    t = datetime.strptime(row["Tidspunkt (UTC)"], "%d.%m.%Y %H:%M:%S").replace(tzinfo=timezone.utc)
                except ValueError:
                    continue
                if lon is None or lat is None:
                    continue
                msg = row["Melding ID"]
                if msg and msg in seen:
                    continue
                if msg:
                    seen.add(msg)
                counts["valid_distinct_day_position_rows"] += 1
                call = row["Radiokallesignal"].strip()
                if not call:
                    continue
                speed = optional_float(row, "Fart", 0, 500)
                if speed is not None:
                    counts["raw_speed_integral_rows"] += int(speed.is_integer())
                    counts["valid_speed_rows"] += 1
                groups[call].append(Fix(t, (lon, lat), speed, optional_float(row, "Kurs", 0, 360)))
    for call, fixes in groups.items():
        unique = {}
        for f in fixes:
            if f.utc in unique and f != unique[f.utc]:
                conflicts[call] += 1
                unique[f.utc] = None
            elif f.utc not in unique:
                unique[f.utc] = f
        groups[call] = sorted((f for f in unique.values() if f is not None), key=lambda x: x.utc)
    return groups, dict(counts), {"original_fields": original_fields, "conflicting_time_groups": sum(conflicts.values())}


def historical_error(groups):
    samples = {j: [] for j in SPAN_BOUNDS}
    for fixes in groups.values():
        for a, truth, b in zip(fixes, fixes[1:], fixes[2:]):
            gaps = ((truth.utc-a.utc).total_seconds(), (b.utc-truth.utc).total_seconds())
            if min(gaps) < 1 or max(gaps) > 3600:
                continue
            upper = next(bound for bound in SPAN_BOUNDS if sum(gaps) <= bound)
            samples[upper].append(distance(truth.position, straight(a,b,truth.utc)))
    return {j: {"triples": len(values), "within_200_m": int(np.count_nonzero(np.asarray(values) <= 200)),
                "q50_q90_q95_m": np.quantile(values, (.5,.9,.95)).tolist() if values else []}
            for j, values in samples.items()}


def evaluate(groups, scopes, t, source):
    masks = {name: prep(poly) for name, (poly, _) in scopes.items()}
    mother_utc = scopes["mother"][1]
    cases = defaultdict(list)
    for fixes in groups.values():
        recent = [f for f in fixes if source["gap"](f.utc, mother_utc) <= 180 and masks["mother"].covers(Point(f.position))]
        joined = bracket(fixes, t)
        stable_near = joined is not None and all(source["great_circle_km"](*f.position) <= 20 for f in joined)
        hour_balance = joined is not None and all(abs((f.utc-t).total_seconds()) <= 3600 for f in joined)
        near_station = stable_near and hour_balance
        if not recent and not near_station:
            continue
        key = "mother_near_time_report" if recent else "station_two_sided_within_hour"
        if joined is None:
            stats = {"has_both_sides": False}
        else:
            before, after = joined
            stats = compare(before, after, t, masks) | {"has_both_sides": True}
            stats["within_one_hour_each_side"] = hour_balance
            stats["within_180s_each_side"] = max(stats["endpoint_gap_seconds"]) <= 180
            stats["local_200m_geometry_admitted"] = bool(
                stats["within_180s_each_side"] and stats["n_models"] == 3
                and stats["maximum_pairwise_model_separation_m"] <= 200
                and stats["model_25kt"]["compatible"]
                and stats["model_25kt"]["safe_outside_radius_m"] <= 200
                and stats["predictions_inside"]["burst_12_vh"] == 3)
        cases[key].append(stats)
    return {arm: sorted(rows, key=lambda row: (len(row), row.get("endpoint_gap_seconds", []))) for arm, rows in cases.items()}


def main():
    source = runpy.run_path(str(PRIOR/"probe.py"))
    prior = json.loads((PRIOR/"receipt.json").read_bytes())
    control = json.loads(NATIVE.read_bytes())
    start, end = map(datetime.fromisoformat, control["exact_site"]["selected_packet_UTC_support"])
    t = start + (end-start)/2
    with requests.Session() as client:
        client.auth = lambda request: request
        scopes, catalogue = source["geometry"](client)
        archive, receipt = source["read"](client, source["ARCHIVE"], source["MAX_ARCHIVE"])
    assert receipt == prior["vms_source"]
    groups, counts, quality = collect(archive, source)
    assert all(counts[k]==n for k,n in prior["csv_aggregates"].items())
    result = evaluate(groups, scopes, t, source)
    assert len(result["mother_near_time_report"]) == prior["matched_scopes"]["mother"]["distinct_vessel_calls"]["extended"]
    evaluated = [x for rows in result.values() for x in rows]
    selected = sum(x.get("local_200m_geometry_admitted", False) for x in evaluated)
    data = dict(catalogue=catalogue, actual_64_packet_midpoint_utc=t.isoformat(), source_receipt=receipt,
                public_rows=counts, field_quality=quality, limited_models_by_cohort=result,
                withheld_fix_error_by_maximum_bracket_seconds=historical_error(groups),
                local_geometry_admitted=selected, recorded_individual_positions=False,
                formally_scored_water_km2=0, protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=HERE/"receipt.json")
    a = p.parse_args()
    a.output.write_bytes((json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n").encode("utf8"))


if __name__ == "__main__":
    main()
