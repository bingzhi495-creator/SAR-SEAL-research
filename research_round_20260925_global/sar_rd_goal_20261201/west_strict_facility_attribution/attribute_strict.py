"""Join exact ordinary strict roles to legal-dated facilities and measured prior peaks."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / part) for part in (
    "west_grd_tile_recovery", "west_dated_fixed_catalog",
)]
from catalog_audit import catalogue, mask_query
from study_edge import LATE, ORIGINAL_HIGH, audit, read_calls, scene_for, two_dates


EXTRA_ROLES = ("explicit_nonship", "unmatched", "duplicate")
STATION_RADIUS_M = 50.
HISTORY_MATCH_M = .01
WINDOW_M = 60.
HISTORY_CONTRAST_DB = 8.


def repeat_features(data, day, calls, center):
    """Read each ordinary high-call feature by exact replay geometry, with separate support."""
    file = audit.ordinary(data / "historical_image_repeat" / f"{day}.npz")
    high = calls[:, 0] >= ORIGINAL_HIGH
    values = np.full((len(calls), 4), np.nan)
    with np.load(file, allow_pickle=False) as record:
        n_reference, n_high, n_grid = map(int, record["counts"])
        assert n_reference + n_high + n_grid == len(record["xy"])
        assert n_high == high.sum()
        rows = slice(n_reference, n_reference + n_high)
        nearest, indexes = cKDTree(record["xy"][rows]).query(center[high])
        assert np.max(nearest) <= HISTORY_MATCH_M and len(np.unique(indexes)) == n_high
        values[high] = record["values"][rows][indexes]
    supported = np.isfinite(values).all(axis=1)
    assert np.array_equal(supported, np.isfinite(values).any(axis=1))
    bright = supported & (values[:, :2] >= HISTORY_CONTRAST_DB).all(axis=1)
    return supported, bright & (values[:, 2] <= WINDOW_M), bright & (values[:, 3] <= WINDOW_M)


def facilities(data, project, day, zone, origin, center, use):
    """Find dated high-confidence facilities at valid measured locations only."""
    when = datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc)
    product = audit.read(project / "later_acquisitions" / day / "reference.json")["product"]
    _, rows = catalogue(product, when.date())
    time_ms = when.timestamp() * 1_000
    padding_ms = 90 * 86400 * 1_000
    stations = [
        (row["structure_id"], lon, lat) for row, lon, lat in rows
        if row["label"] == "oil" and row["label_confidence"] == "high"
        and row["structure_start_date"] <= time_ms - padding_ms
        and row["structure_end_date"] >= time_ms + padding_ms
    ]
    transform = Transformer.from_crs(4326, 32600 + int(zone), always_xy=True)
    xy = np.empty((0, 2))
    if stations:
        longitude, latitude = np.array([(a, b) for _, a, b in stations]).T
        xy = np.column_stack(transform.transform(longitude, latitude))
    actual = mask_query(data, day, origin)
    active = actual(xy) if len(xy) else np.empty(0, dtype=bool)
    site_ids = np.asarray([s[0] for s in stations], dtype=object)[active]
    xy = xy[active]
    within = np.zeros(len(center), dtype=bool)
    known_site = np.full(len(center), None, dtype=object)
    if len(xy):
        distance, nearest = cKDTree(xy).query(center[use])
        within[use] = distance <= STATION_RADIUS_M
        known_site[use] = np.where(distance <= STATION_RADIUS_M, site_ids[nearest], None)
    return within, known_site, len(xy)


def summarize(indices, support, strict_repeat, rotated, close):
    hit = support[indices]
    both = close[indices] & hit
    true, sham = strict_repeat[indices], rotated[indices]
    return {
        "count": len(indices),
        "repeat_supported": int(hit.sum()),
        "two_bright_peaks_colocated": int(true.sum()),
        "two_bright_peaks_rotated_colocated": int(sham.sum()),
        "eligible_facility_within_50m": int(close[indices].sum()),
        "repeat_supported_near_facility": int(both.sum()),
        "facility_and_repeat": int((both & true).sum()),
        "facility_and_rotated_repeat": int((both & sham).sum()),
        "facility_and_repeat_only": int((both & true & ~sham).sum()),
        "facility_and_rotated_only": int((both & sham & ~true).sum()),
    }


def replay_fixed_cut(graph, calls, retained, cut, drops):
    """Reapply the original assignment to an altered accepted set at the same score cut."""
    counts = {}
    strict = retained & (calls[:, 0] >= cut)
    for arm, drop in drops.items():
        dropped = strict & drop
        observations = graph.mark(calls[strict & ~drop])
        roles = Counter(r[1] for r in observations)
        tp, extra = roles["tp"], sum(roles[s] for s in EXTRA_ROLES)
        counts[arm] = dict(matched_ships=int(tp), counted_extra=int(extra), ignored=int(roles["ignored"]),
                           retained_alerts=len(observations), removed_alerts=int(dropped.sum()))
    return counts


def run_day(data, project, day, thresholds, expected):
    calls, zone, origin = read_calls(data, project, day, "full")
    center = origin + 20 * np.column_stack((calls[:, 2] + .5, -calls[:, 1] - .5))
    scope = audit.references(project, data, day, origin)["full"]
    graph = scene_for(calls, scope, origin)
    gate = two_dates(project, graph.positions)
    modes = {
        "catalogue_strict": graph.mark(calls[~gate]),
        "original_strict": graph.mark(calls),
    }
    cohorts = {}
    keep = np.zeros(len(calls), dtype=bool)
    for mode, observations in modes.items():
        strict = [r for r in observations if r[0] >= thresholds[mode]]
        high = [r for r in observations if r[0] >= ORIGINAL_HIGH]
        assert Counter(r[1] for r in strict) == expected[mode][day]
        roles = ("tp", *EXTRA_ROLES, "ignored")
        cohorts[mode] = {role: np.array([r[3] for r in strict if r[1] == role], dtype=int) for role in roles}
        strict_ships = {r[2] for r in strict if r[1] == "tp"}
        cohorts[mode]["weak_ships_high_hit_missed_strict"] = np.array(
            [r[3] for r in high if r[1] == "tp" and r[2] not in strict_ships], dtype=int
        )
        for rows in cohorts[mode].values():
            keep[rows] = True
    assert np.all(calls[keep, 0] >= ORIGINAL_HIGH)
    support, true, sham = repeat_features(data, day, calls, center)
    close, site_ids, station_count = facilities(data, project, day, zone, origin, center, keep)
    drops = {
        "unaltered": np.zeros_like(support),
        "dated_facility_and_colocated_repeat": close & true,
        "dated_facility_and_rotated_repeat": close & sham,
        "colocated_repeat_only": true,
        "rotated_repeat_only": sham,
    }
    confirmed_by_mode = {}
    for mode, arms in cohorts.items():
        strict_extra = np.concatenate([arms[role] for role in EXTRA_ROLES])
        confirmed_by_mode[mode] = set(site_ids[strict_extra[true[strict_extra] & close[strict_extra]]])
    return ({
        "dated_eligible_facilities_in_ordinary_mask": station_count,
        "reference_ship_count": len(graph.ship_ids),
        "cohorts": {
            mode: {role: summarize(rows, support, true, sham, close) for role, rows in arms.items()}
            for mode, arms in cohorts.items()
        },
        "retrospective_fixed_cut_replay": {
            mode: replay_fixed_cut(
                graph, calls, ~gate if mode == "catalogue_strict" else np.ones_like(gate), thresholds[mode], drops
            )
            for mode in modes
        },
    }, confirmed_by_mode)


def run(data, project):
    methods = audit.read(PUBLIC / "west_grd_tile_recovery" / "results.json")["scopes"]["full"]["methods"]
    fixed = {
        "catalogue_strict": methods["catalogue"]["locked"]["cal_strict"],
        "original_strict": methods["original"]["locked"]["cal_strict"],
    }
    thresholds = {key: case["threshold"] for key, case in fixed.items()}
    wanted = {key: {day: Counter(roles) for day, roles in case["days"].items()} for key, case in fixed.items()}
    with ThreadPoolExecutor(max_workers=2) as workers:
        jobs = {day: workers.submit(run_day, data, project, day, thresholds, wanted) for day in LATE}
        staged = {day: job.result() for day, job in jobs.items()}
    days = {day: results for day, (results, _) in staged.items()}
    total, replay = {}, {}
    for row in days.values():
        for mode, roles in row["cohorts"].items():
            summaries = total.setdefault(mode, {})
            for role, summary in roles.items():
                summaries.setdefault(role, Counter()).update(summary)
        for mode, arms in row["retrospective_fixed_cut_replay"].items():
            table = replay.setdefault(mode, {})
            for arm, counts in arms.items():
                table.setdefault(arm, Counter()).update(counts)
    distinct = {
        mode: len(set.union(*(by_mode[mode] for _, by_mode in staged.values())))
        for mode in thresholds
    }
    return {
        "evaluated_development_days": list(days),
        "exact_july_locked_thresholds": thresholds,
        "original_high_cut_for_weak_ships": float(ORIGINAL_HIGH),
        "station_radius_m": STATION_RADIUS_M,
        "facility_date_margin_each_side_days": 90,
        "same_track_repeat_peak_min_db": HISTORY_CONTRAST_DB,
        "same_track_repeat_peak_max_distance_m": WINDOW_M,
        "days": days,
        "pooled": total,
        "qualifying_distinct_dated_facility_count_on_strict_extras": distinct,
        "retrospective_fixed_cut_replay": replay,
        "corroboration_gate_calibrated_on_july": False,
        "identity_labels_changed": False,
        "formal_confirmation_scored": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    result = run(args.data, args.project)
    (HERE / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
