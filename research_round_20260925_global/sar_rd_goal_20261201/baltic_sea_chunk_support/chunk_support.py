"""Compute budgeted Polish marine cells whose full nominal range support can be read."""
import argparse
from collections import defaultdict
from datetime import timedelta
from hashlib import sha256
from itertools import product
import json
from math import ceil
from pathlib import Path
import sys

import numpy as np
from shapely import box, covers, make_valid, segmentize, transform
from shapely.geometry import shape
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "baltic_rf_free_coverage"
sys.path.insert(0, str(PREVIOUS))

from coverage import DOMAIN, LISTING, POLAND, PRODUCT, Reader, WFS_OPTIONS, equal_area, focused, marine_polygon, stamp
from range_geometry import official_orbit

GROUPS = (25, 31, 22)
GRID_M = 500
TILE_KM2 = (GRID_M / 1_000) ** 2
TARGETS_KM2 = (3000, 3300, 3600)
NEIGHBOR_M = 800.
DELAY_MARGINS = (0., 2000.)
MIGRATION_TIMING_SLACK_M = .2
WITNESS_GROUPS = (25, 31)
WITNESS_PULSES = 32
WITNESS_LAGS = 512
WGS84_A = 6378137.
E2 = 6.6943799901413165e-3
E = np.sqrt(E2)
ASPECT = np.array([np.cos(np.deg2rad(55.)), 1 / np.cos(np.deg2rad(55.))])
SPEED_OF_LIGHT = 299792458.
MIN_LAT, MAX_LAT = map(np.deg2rad, DOMAIN.bounds[1::2])
# Upper-bound physical distance from the centre to any point of a tile. These
# factors bound the longitudinal and northward WGS84 metric in the map domain.
MAP_STRETCH = max(np.cos(MIN_LAT) / (ASPECT[0] * np.sqrt(1 - E2)),
                  ASPECT[0] / np.cos(MAX_LAT))
CELL_SLACK_M = GRID_M / np.sqrt(2) * MAP_STRETCH


def plot_project(p):
    return equal_area(p) * ASPECT


def inverse(p):
    x, y = (p / ASPECT).T
    q = 2 * y / WGS84_A
    phi = np.arcsin(q / 2)
    for _ in range(6):
        s = np.sin(phi)
        d = 1 - E2 * s**2
        q_now = (1 - E2) * (s / d - np.log((1 - E * s) / (1 + E * s)) / (2 * E))
        der = 2 * (1 - E2) * np.cos(phi) / d**2
        phi -= (q_now - q) / der
    return np.stack((x / WGS84_A, phi), axis=1)


def ecef(grid):
    lon, lat = inverse(grid).T
    n = WGS84_A / np.sqrt(1 - E2 * np.sin(lat)**2)
    return np.column_stack((n * np.cos(lat) * np.cos(lon), n * np.cos(lat) * np.sin(lon),
                            n * (1 - E2) * np.sin(lat)))


def pulses(group, orbit):
    t0 = stamp(group["first_utc"])
    return np.stack([orbit(t0 + timedelta(seconds=i * group["pri_seconds"]))
                     for i in range(group["shape"][0])])


def migration(xyz, xyz_pulse):
    distance_low = np.empty(len(xyz), dtype=float)
    distance_high = np.empty(len(xyz), dtype=float)
    for start in range(0, len(xyz), 160):
        rows = slice(start, start + 160)
        d = np.linalg.norm(xyz[rows, None, :] - xyz_pulse[None, :, :], axis=2)
        distance_low[rows] = d.min(axis=1)
        distance_high[rows] = d.max(axis=1)
    return distance_low, distance_high


def needed_chunks(group, measured_low, measured_high, buffer):
    columns = group["shape"][1]
    width = group["chunk_shape"][1]
    independent_spacing = SPEED_OF_LIGHT / (2 * group["fast_time_hz"])
    first = group["uncalibrated_zero_lag_slant_m"]
    chirp = group["chirp_samples"]
    # Put a complete bin on each side for range interpolation before linear matched filtering.
    lag_low = np.floor((measured_low - first - buffer) / independent_spacing).astype(int) - 1
    lag_high = np.ceil((measured_high - first + buffer) / independent_spacing).astype(int) + 1
    last_raw = lag_high + chirp - 1
    valid = (lag_low >= 0) & (last_raw < columns)
    return lag_low, last_raw, lag_low // width, last_raw // width, valid


def ranges_for_group(geometry, xs, spatial_tiles, orbit, group):
    indices = np.flatnonzero(covers(geometry, spatial_tiles))
    centres = xs[indices]
    xyz = ecef(centres)
    half = GRID_M / 2
    corners = np.stack([np.linalg.norm(ecef(centres + [dx, dy]) - xyz, axis=1)
                        for dx, dy in product([-half, half], repeat=2)]).max(axis=0)
    if np.max(corners) > CELL_SLACK_M:
        raise ValueError("Projected tile corner exceeds the WGS84 neighbourhood bound")
    xyz_pulse = pulses(group, orbit)
    low, high = migration(xyz, xyz_pulse)
    # Independently compute extrema by scalar Euclidean expressions at two variation endpoints.
    witnesses = [int(np.argmin(high - low)), int(np.argmax(high - low)),
                 int(np.argmin(low)), int(np.argmax(high))]
    worst_err = 0.
    for i in witnesses:
        delta = xyz_pulse - xyz[i]
        distance = np.sqrt(delta[:, 0] ** 2 + delta[:, 1] ** 2 + delta[:, 2] ** 2)
        worst_err = max(worst_err, abs(low[i] - min(distance)), abs(high[i] - max(distance)))
    if worst_err > 1e-7:
        raise ValueError("Grouped migration and direct point calculation differ")
    early_low, early_high = migration(xyz, xyz_pulse[:WITNESS_PULSES])
    return {"indices": indices, "low": low, "high": high, "early_low": early_low, "early_high": early_high,
            "buffer": NEIGHBOR_M + CELL_SLACK_M + MIGRATION_TIMING_SLACK_M,
            "maximum_cell_corner_m": float(corners.max()), "spot_check_cells": len(set(witnesses)),
            "maximum_migration_span_m": float(np.max(high - low)),
            "independent_extrema_max_abs_difference_m": float(worst_err)}


def inventory(reader, group):
    endpoint = f"{LISTING}{PRODUCT}/burst_{group['group']}/echo/c?recursive=true&limit=200"
    listing = reader.json(endpoint, 128000)
    size = {(int(item["path"].split("/")[-2]), int(item["path"].split("/")[-1])): int(item["size"])
            for item in listing if item["type"] == "file"}
    y, x = [ceil(total / chunk) for total, chunk in zip(group["shape"], group["chunk_shape"], strict=True)]
    if set(size) != set(product(range(y), range(x))) or min(size.values()) < 1:
        raise ValueError("Unexpected public storage chunk IDs")
    return [sum(size[row, column] for row in range(y)) for column in range(x)], size


def raw_bitmask(first, last):
    return (1 << (last + 1)) - (1 << first)


def chosen_options(rows, group, x_cost, margin):
    low, high, first, last, valid = needed_chunks(group, rows["low"], rows["high"], rows["buffer"] + margin)
    required = defaultdict(int)
    for i, a, b in zip(rows["indices"][valid], first[valid], last[valid], strict=True):
        required[raw_bitmask(int(a), int(b))] |= 1 << int(i)
    x_count = len(x_cost)
    unique = {}
    for selected in range(1 << x_count):
        area = 0
        for needed, bits in required.items():
            if needed & selected == needed:
                area |= bits
        cost = sum(x_cost[x] for x in range(x_count) if selected & (1 << x))
        if area not in unique or cost < unique[area][0]:
            unique[area] = (cost, selected)
    options = sorted((cost, selected, mask) for mask, (cost, selected) in unique.items())
    frontier = []
    for cost, selected, active in options:
        if any(active & ~prior[2] == 0 for prior in frontier):
            continue
        frontier.append((cost, selected, active))
    return frontier, (low, high, first, last, valid)


def solve(frontiers, target):
    best = None
    broadest = 0
    for triple in product(*frontiers):
        a, b, c = triple
        covered = (a[2] | b[2] | c[2]).bit_count()
        broadest = max(covered, broadest)
        if covered < target:
            continue
        key = (a[0] + b[0] + c[0], -covered, a[1], b[1], c[1])
        if best is None or key < best[0]:
            best = key, triple
    return best, broadest


def validation(group, rows, required, selection):
    low, high, first, last, valid = required
    positions = [i for i in np.flatnonzero(valid)
                 if raw_bitmask(int(first[i]), int(last[i])) & selection == raw_bitmask(int(first[i]), int(last[i]))]
    width = group["chunk_shape"][1]
    if not len(positions):
        return {"allocated_cells": 0, "sampled_edge_cells": 0}
    active = {j for j in range(8) if selection & (1 << j)}
    check = sorted(set((positions[0], positions[-1], min(positions, key=lambda i: low[i]),
                        max(positions, key=lambda i: high[i]))))
    for i in check:
        raw_samples = np.arange(low[i], high[i] + 1)
        if not set(raw_samples // width).issubset(active):
            raise ValueError("Discrete chirp witness needs an unselected storage column")
    return {"allocated_cells": len(positions), "sampled_edge_cells": len(check),
            "minimum_raw_sample": int(min(low[positions])), "maximum_raw_sample": int(max(high[positions])),
            "maximum_cell_corner_m": rows["maximum_cell_corner_m"],
            "independent_migration_check_cells": rows["spot_check_cells"],
            "independent_migration_max_error_m": rows["independent_extrema_max_abs_difference_m"]}


def runs(work, costs):
    output = {}
    for margin in DELAY_MARGINS:
        all_options, needed = zip(*(chosen_options(rows, group, costs[group["group"]], margin)
                                    for group, rows in work), strict=True)
        by_target = {}
        for target in TARGETS_KM2:
            optimum, most = solve(all_options, ceil(target / TILE_KM2))
            outcome = {"margin_m_in_each_slant_direction": margin, "max_feasible_marine_km2": most * TILE_KM2,
                       "non_dominated_options": [len(x) for x in all_options]}
            if optimum is not None:
                key, triple = optimum
                groups = {}
                for (group, rows), (_, selected, _), needed_row in zip(work, triple, needed, strict=True):
                    x = [i for i in range(len(costs[group["group"]])) if selected & (1 << i)]
                    groups[str(group["group"])] = {"storage_columns": x,
                                                   **validation(group, rows, needed_row, selected)}
                outcome.update(selected_marine_km2=-key[1] * TILE_KM2, compressed_bytes=key[0],
                               group_details=groups)
            by_target[str(target)] = outcome
        output[str(int(margin))] = by_target
    return output


def geographic_witness(group, rows, inventory_record, used_columns):
    spacing = SPEED_OF_LIGHT / (2 * group["fast_time_hz"])
    origin = group["uncalibrated_zero_lag_slant_m"]
    low, high = (rows["early_low"] - origin) / spacing, (rows["early_high"] - origin) / spacing
    middle = (low + high) / 2
    start = np.floor(middle).astype(int) - WITNESS_LAGS // 2
    end = start + WITNESS_LAGS - 1
    first, last = start, end + group["chirp_samples"] - 1
    width = group["chunk_shape"][1]
    _, _, _, _, valid = needed_chunks(group, rows["low"], rows["high"], rows["buffer"] + 2000.)
    steady = np.flatnonzero(valid & (first >= 0) & (last < group["shape"][1]) & (low >= start) & (high <= end))
    center = np.median(middle[steady])
    options = []
    for row in steady:
        x = list(range(int(first[row] // width), int(last[row] // width) + 1))
        if set(x).issubset(used_columns):
            options.append((len(x), abs(middle[row] - center), int(row), x))
    _, _, row, columns = min(options)
    return {"pulse_count": WITNESS_PULSES, "slow_time_row": 0, "lag_count": WITNESS_LAGS,
            "expected_early_cell_lag_support": [float(low[row]), float(high[row])],
            "expected_whole_window_lags": [int(start[row]), int(end[row])],
            "expected_raw_interval": [int(first[row]), int(last[row])],
            "compressed_chunk_bytes_by_column": {str(x): inventory_record[0, x] for x in columns}}


def run(ocean_path):
    prior = json.loads((PREVIOUS / "coverage.json").read_bytes())
    pm = {row["group"]: row for row in prior["groups"]}
    assert all(pm[g]["swath"] == "IW3" and pm[g]["full_declared_pulse_count_for_swath"] for g in GROUPS)
    reader = Reader()
    area = marine_polygon(json.loads(ocean_path.read_bytes()), DOMAIN)
    poland = make_valid(shape(reader.json(POLAND, 800000, params=WFS_OPTIONS)["features"][0]["geometry"]))
    coast = area.intersection(poland)
    entries = {row["id"]: row["polygon"] for row in focused(reader)}
    polygons = {g: transform(segmentize(entries[pm[g]["slc_burst"]].intersection(coast), .01), plot_project)
                for g in GROUPS}
    a, b, c, d = unary_union(list(polygons.values())).bounds
    xs, ys = np.meshgrid(np.arange(np.floor(a / GRID_M), np.ceil(c / GRID_M)) * GRID_M + GRID_M / 2,
                         np.arange(np.floor(b / GRID_M), np.ceil(d / GRID_M)) * GRID_M + GRID_M / 2)
    centres = np.stack((xs.ravel(), ys.ravel()), axis=1)
    half = GRID_M / 2
    tiles = box(centres[:, 0] - half, centres[:, 1] - half, centres[:, 0] + half, centres[:, 1] + half)
    nominal = np.logical_or.reduce([covers(geom, tiles) for geom in polygons.values()])
    orbit, receipt = official_orbit()
    work, costs, inventory_records, exact_sizes = [], {}, {}, {}
    for g in GROUPS:
        group = pm[g]
        rows = ranges_for_group(polygons[g], centres, tiles, orbit, group)
        print("all pulses and tiles", g, group["shape"][0], len(rows["indices"]), flush=True)
        work.append((group, rows))
        costs[g], exact_sizes[g] = inventory(reader, group)
        inventory_records[str(g)] = {"column_compressed_bytes_over_all_slow_time": costs[g],
                                     "chunk_objects": len(exact_sizes[g]),
                                     "full_burst_compressed_bytes": sum(costs[g])}
    total = sum(sum(x) for x in costs.values())
    if total != 122448401:
        raise ValueError("Publisher object-list size differs from prior recorded full download")
    outcomes = runs(work, costs)
    main = outcomes["2000"]["3000"]["group_details"]
    witness_plan = {str(g["group"]): geographic_witness(g, rows, exact_sizes[g["group"]],
                                                       main[str(g["group"])]["storage_columns"])
                    for g, rows in work if g["group"] in WITNESS_GROUPS}
    for by_target in outcomes.values():
        for r in by_target.values():
            if "compressed_bytes" in r:
                r["savings_bytes_from_full"] = total - r["compressed_bytes"]
    return {"objective_nominal_polish_marine_km2": TARGETS_KM2, "candidate_groups": list(GROUPS),
            "source_timing_scope": "measured first header plus declared constant PRI for all source pulses",
            "sample_interpolation_bins_per_end": 1,
            "assumed_pulse_timing_slant_slack_m": MIGRATION_TIMING_SLACK_M,
            "tile_centre_to_any_point_sufficient_slant_slack_m": CELL_SLACK_M,
            "neighbor_slant_protection_m": NEIGHBOR_M, "sea_cell_side_equal_area_m": GRID_M,
            "required_slow_time_rows_zero_indexed_inclusive": [0, 15],
            "object_path_suffix_pattern": "burst_{group}/echo/c/{slow_time_row}/{fast_time_column}",
            "full_nominal_covered_sea_cells": int(np.count_nonzero(nominal)),
            "full_nominal_polish_sea_km2": float(np.count_nonzero(nominal) * TILE_KM2),
            "range_axis_storage_inventory": inventory_records,
            "full_download_compressed_bytes": total, "public_metadata_received_bytes": reader.used + receipt["orbit_transport_received_bytes"],
            "official_orbit_metadata": receipt, "options": outcomes, "actual_measured_detection_area_km2": None,
            "independent_waveform_witness_plan": witness_plan,
            "complex_waveform_downloaded_bytes": 0, "formal_confirmation_scored": False,
            "ocean_source_sha256": sha256(ocean_path.read_bytes()).hexdigest(),
            "registered_coverage_sha256": sha256((PREVIOUS / "coverage.json").read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ocean", type=Path)
    args = parser.parse_args()
    result = run(args.ocean)
    (HERE / "chunk_support.json").write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(result["options"], flush=True)
