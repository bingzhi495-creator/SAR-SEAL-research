"""Aggregate nearby recurring Nightfire site support without reading object labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen

import numpy as np
from openpyxl import load_workbook
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree, distance

HERE = Path(__file__).resolve().parent
for sibling in ("west_grd_novelty", "within_scene_context"):
    sys.path.insert(0, str(HERE.parent / sibling))
from context import masks
from source_candidates import audit, original
from early_reference import inverse_utm, utm

WEBSITE = "https://eogdata.mines.edu/global_flare_data/"
WORKBOOKS = {
    2017: ("VIIRS_Global_flaring_d.7_slope_0.029353_2017_web_v1.xlsx",
           "flares_upstream", "Detection_frequency_2017", "Clear_obs_2017", "BCM_2017"),
    2018: ("VIIRS_Global_flaring_d.7_slope_0.029353_2018_web.xlsx",
           "flares upstream", "Detection frequency 2018", "Clear obs 2018", "BCM 2018"),
}
LIMIT = 1_400_000
ZONE, CELL, TILE = 31, 20, 512
WINDOW_MARGIN_M = 3_000
RECURRENCE_M = 750
DISTANCE_M = (200, 500, 750)
DISPLACEMENT_M = 1_200
SHIFTS_RC = {
    "current": (0, 0),
    "east": (0, DISPLACEMENT_M // CELL),
    "west": (0, -DISPLACEMENT_M // CELL),
    "north": (-DISPLACEMENT_M // CELL, 0),
    "south": (DISPLACEMENT_M // CELL, 0),
}


def bounds(scenes):
    low, high = [], []
    for scene in scenes.values():
        origin = scene["origin"]
        for (top, left), mask in scene["full"].items():
            height, width = mask.shape
            low.append(origin + (CELL * left, -CELL * (top + height)))
            high.append(origin + (CELL * (left + width), -CELL * top))
    return np.min(low, axis=0) - WINDOW_MARGIN_M, np.max(high, axis=0) + WINDOW_MARGIN_M


def source(year, window):
    filename, sheet, frequency, clear, volume = WORKBOOKS[year]
    url = WEBSITE + filename
    with urlopen(Request(url, headers={"User-Agent": "PublicResearch/1.0"}), timeout=20) as response:
        if response.geturl() != url or response.status != 200:
            raise ValueError(f"Unexpected official asset response for {year}")
        payload = response.read(LIMIT + 1)
        if not 0 < len(payload) <= LIMIT or not payload.startswith(b"PK\x03\x04"):
            raise ValueError(f"Invalid or over-budget source for {year}")
        last_modified = response.headers.get("Last-Modified")
    book = load_workbook(BytesIO(payload), read_only=True, data_only=True)
    ll = []
    try:
        rows = book[sheet].iter_rows(values_only=True)
        index = {name: i for i, name in enumerate(next(rows))}
        ll_idx = [index[k] for k in ("Latitude", "Longitude")]
        evidence_idx = [index[k] for k in (frequency, clear, volume)]
        lower, upper = window
        geo = inverse_utm(np.array([[x, y] for x in (lower[0], upper[0])
                                    for y in (lower[1], upper[1])]), ZONE)
        geo_min, geo_max = geo.min(axis=0) - .05, geo.max(axis=0) + .05
        for row in rows:
            try:
                coords = np.array([float(row[i]) for i in ll_idx])
                evidence = [float(row[i]) for i in evidence_idx]
            except (TypeError, ValueError):
                continue
            if (np.isfinite(coords).all() and np.isfinite(evidence).all()
                    and np.min(evidence) > 0 and np.all(geo_min <= coords)
                    and np.all(coords <= geo_max)):
                ll.append(coords)
        created = book.properties.created
        modified = book.properties.modified
    finally:
        book.close()
    lat, lon = np.asarray(ll, dtype=float).reshape(-1, 2).T
    projected = utm(lon, lat, ZONE)
    inside = ((lower <= projected) & (projected <= upper)).all(axis=1)
    sites = np.unique(projected[inside], axis=0)
    return sites, {
        "url": url, "bytes": len(payload), "sha256": sha256(payload).hexdigest(),
        "http_last_modified": last_modified,
        "workbook_created": created.isoformat() if created else None,
        "workbook_modified": modified.isoformat() if modified else None,
        "positive_regional_rows": int(inside.sum()),
        "unique_regional_points": len(sites),
    }


def recurrent(old, recent):
    if not len(old) or not len(recent):
        return recent[:0], np.array([])
    distance_m = distance.cdist(old, recent)
    penalty = (len(old) + 1) * (RECURRENCE_M + 1)
    possible = np.where(distance_m <= RECURRENCE_M, distance_m, 2 * penalty)
    padded = np.column_stack((possible, np.full((len(old), len(old)), penalty)))
    rows, cols = linear_sum_assignment(padded)
    keep = cols < len(recent)
    return recent[cols[keep]], distance_m[rows[keep], cols[keep]]


def in_domain(rc, domains):
    at = np.zeros(len(rc), dtype=bool)
    tiles = rc // TILE * TILE
    for top, left in np.unique(tiles, axis=0):
        block = domains.get((top, left))
        if block is None:
            continue
        ids = np.flatnonzero((tiles[:, 0] == top) & (tiles[:, 1] == left))
        rr, cc = (rc[ids] - (top, left)).T
        inside = (rr < block.shape[0]) & (cc < block.shape[1])
        at[ids[inside]] = block[rr[inside], cc[inside]]
    return at


def site_centers(sites, origin, domains):
    east, north = (sites - origin).T
    rc = np.floor(np.column_stack((-north, east)) / CELL).astype(int)
    return int(in_domain(rc, domains).sum())


def queries(calls, origin, domains, sites):
    rc = calls[:, 1:3].astype(int)
    if not np.array_equal(calls[:, 1:3], rc):
        raise ValueError("Expected integer grid candidate coordinates")
    checked = {}
    nearest = {}
    tree = cKDTree(sites)
    for direction, shift in SHIFTS_RC.items():
        moved = rc + shift
        checked[direction] = in_domain(moved, domains)
        xy = origin + CELL * np.column_stack((moved[:, 1] + .5, -moved[:, 0] - .5))
        nearest[direction] = tree.query(xy)[0]
    support = np.logical_and.reduce(list(checked.values()))
    return checked["current"], support, nearest


def measure(calls, origin, domains, sites):
    rc = calls[:, 1:3].astype(int)
    high = calls[:, 0] >= audit.ORIG_CUT
    tree = cKDTree(sites)
    on_mask, support, nearest = queries(calls, origin, domains, sites)
    current_dist = nearest["current"]
    result = {
        "domain_sites": site_centers(sites, origin, domains),
        "domain_cells": sum(int(block.sum()) for block in domains.values()),
        "populations": {},
    }
    for name, bank in (("all", np.ones(len(rc), dtype=bool)), ("fixed_high", high)):
        represented = bank & on_mask
        shared = bank & support
        result["populations"][name] = {
            "candidates": int(bank.sum()),
            "current_supported": int(represented.sum()),
            "all_five_supported": int(shared.sum()),
            "current_query_hits": {
                r: int((represented & (current_dist <= r)).sum()) for r in DISTANCE_M
            },
            "common_support_hits": {
                r: {k: int((shared & (v <= r)).sum()) for k, v in nearest.items()}
                for r in DISTANCE_M
            },
            "unique_sites_hit_current": {
                r: len({i for group in tree.query_ball_point(
                    origin + CELL * np.column_stack((rc[represented, 1] + .5,
                                                     -rc[represented, 0] - .5)), r)
                        for i in group}) for r in DISTANCE_M
            },
            "nearest_site_distance_m": (round(float(current_dist[represented].min()), 6)
                                        if represented.any() and len(sites) else None),
        }
    return result


def prepare(data):
    scenes = {}
    for day in audit.DAYS:
        full = original(data, day, "full")
        scenes[day] = {
            "origin": audit.origin(data, day, full),
            "full": masks(data, day, "full"),
            "sub": masks(data, day, "sub"),
            "calls": {"full": full, "sub": original(data, day, "sub")},
        }
    window = bounds(scenes)
    with ThreadPoolExecutor(max_workers=2) as pool:
        older, recent = pool.map(lambda year: source(year, window), WORKBOOKS)
    sites, pair_distances = recurrent(older[0], recent[0])
    return scenes, sites, pair_distances, dict(zip(WORKBOOKS, (older[1], recent[1])))


def overview(scenes, sites, pair_distances, sources):
    return {
        "years": sources,
        "recurrent_sites": len(sites),
        "pair_distance_m_p00_p25_p50_p75_p100": (
            np.round(np.percentile(pair_distances, (0, 25, 50, 75, 100)), 6).tolist()
            if len(sites) else None),
        "distance_thresholds_m": DISTANCE_M,
        "displacement_m": DISPLACEMENT_M,
        "fixed_detector_cut": audit.ORIG_CUT,
        "scenes": {day: {scope: measure(scene["calls"][scope], scene["origin"],
                                     scene[scope], sites) for scope in ("full", "sub")}
                   for day, scene in scenes.items()},
    }


def run(data):
    return overview(*prepare(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "coverage.json")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.data), indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
