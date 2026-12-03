"""Intersect a fixed Baltic range-acquisition plan with azimuth-time support proxies."""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq
from shapely import box, covers, make_valid, segmentize, transform
from shapely.geometry import shape
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
RANGE_DIR = HERE.parent / "baltic_sea_chunk_support"
sys.path.insert(0, str(RANGE_DIR))

from chunk_support import (CELL_SLACK_M, DOMAIN, GRID_M, GROUPS, MAP_STRETCH, NEIGHBOR_M, POLAND,
                           PREVIOUS, Reader, TILE_KM2, WFS_OPTIONS, ecef, focused, marine_polygon, migration,
                           needed_chunks, official_orbit, plot_project, pulses, stamp)

WINDOWS = (32, 64, 96, 128, 256)
ORBIT_DERIVATIVE_SPAN_S = .01
GUARD_PULSES = 1
NOMINAL_TOPS_SWING_DEG = .60
NOMINAL_FULL_BEAM_DEG = .23
POINTING_OFFSETS_DEG = (-.05, 0., .05)
SOURCE_TIME_SLACK_S = .000020
NEIGHBOR_BOUND_M = CELL_SLACK_M + NEIGHBOR_M
DELAY_MARGIN_M = 2000.
PLAN_TARGETS = (3000, 3300, 3600)


def states(group, orbit):
    positions = pulses(group, orbit)
    start = stamp(group["first_utc"])
    period = group["pri_seconds"]
    h = ORBIT_DERIVATIVE_SPAN_S
    p_minus = np.stack([orbit(start + timedelta(seconds=i * period - h)) for i in range(len(positions))])
    p_plus = np.stack([orbit(start + timedelta(seconds=i * period + h)) for i in range(len(positions))])
    velocity = (p_plus - p_minus) / (2 * h)
    accel = (p_plus - 2 * positions + p_minus) / h**2
    dt_actual = (stamp(group["last_utc"]) - start).total_seconds()
    dt_nominal = period * (len(positions) - 1)
    if abs(dt_actual - dt_nominal) > SOURCE_TIME_SLACK_S:
        raise ValueError("Declared ending clock exceeds timing slack")
    return positions, velocity, accel


def coincidences(xyz, position, velocity):
    """Conservative whole-neighbourhood bracket within declared pulse times."""
    norms = np.linalg.norm(velocity, axis=1)
    raw_margin = NEIGHBOR_BOUND_M + SOURCE_TIME_SLACK_S * norms.max()
    centre_low = (xyz - position[0]) @ velocity[0]
    centre_high = (xyz - position[-1]) @ velocity[-1]
    centre = (centre_low >= 0) & (centre_high <= 0)
    full = {}
    for n in WINDOWS:
        k = int(np.ceil((n - 1) / 2)) + GUARD_PULSES
        left = (xyz - position[k]) @ velocity[k]
        right = (xyz - position[-1 - k]) @ velocity[-1 - k]
        full[n] = (left >= norms[k] * raw_margin) & (right <= -norms[-1 - k] * raw_margin)
    # The stacked masks must be nested and each full-neighbourhood tile has an eligible centre.
    if np.any(full[32] & ~centre) or any(np.any(full[b] & ~full[a]) for a, b in zip(WINDOWS, WINDOWS[1:])):
        raise ValueError("Azimuth-time neighbourhood masks are not nested")
    return centre, full


def tops_counts(xyz, position, velocity, full_pulse_seconds):
    """Coarse physical sensitivity using a nominal linear TOPS scan and azimuth main lobe."""
    velocity_unit = velocity / np.linalg.norm(velocity, axis=1)[:, None]
    steer = np.linspace(-NOMINAL_TOPS_SWING_DEG, NOMINAL_TOPS_SWING_DEG, len(position))
    # Main-lobe margin also reserves the angle corresponding to the full sea neighbourhood.
    angular_timing_slack = SOURCE_TIME_SLACK_S * (2 * NOMINAL_TOPS_SWING_DEG / full_pulse_seconds + .60)
    store = {a: np.zeros(len(xyz), dtype=int) for a in POINTING_OFFSETS_DEG}
    for start in range(0, len(xyz), 128):
        block = slice(start, start + 128)
        point = xyz[block, None, :] - position[None, :, :]
        ranges = np.linalg.norm(point, axis=2)
        squint = np.rad2deg(np.arcsin(np.einsum("ijk,jk->ij", point, velocity_unit) / ranges))
        relative = squint - steer
        if np.max(np.diff(relative, axis=1)) >= 0:
            raise ValueError("Nominal scan and computed squint do not establish a monotonic azimuth sweep")
        allowance = np.rad2deg(np.arcsin(NEIGHBOR_BOUND_M / (ranges - NEIGHBOR_BOUND_M))).max(axis=1)
        allowance += angular_timing_slack
        for bias in POINTING_OFFSETS_DEG:
            good = np.abs(relative - bias) <= (NOMINAL_FULL_BEAM_DEG / 2 - allowance[:, None])
            any_gap = (good[:, 1:] & ~good[:, :-1]).sum(axis=1) > 1
            any_gap |= good[:, 0] & np.any(good[:, 1:] & ~good[:, :-1], axis=1)
            if np.any(any_gap):
                raise ValueError("Azimuth illumination count has separated runs")
            store[bias][block] = np.maximum(0, good.sum(axis=1) - 2 * GUARD_PULSES)
    return store


def numeric_crossing_checks(group, xyz, samples, accepted, orbit):
    """Independently re-solve selected first/centre/last accepted cells in continuous UTC."""
    t0 = stamp(group["first_utc"])
    span_s = (len(samples) - 1) * group["pri_seconds"]
    eligible = np.flatnonzero(accepted)
    witnesses = np.unique(eligible[[0, len(eligible) // 2, -1]])
    margins = []
    for cell in witnesses:
        def radial_scalar(t):
            centre = t0 + timedelta(seconds=t)
            pos = orbit(centre)
            v = (orbit(centre + timedelta(milliseconds=20)) - orbit(centre - timedelta(milliseconds=20))) / .04
            return np.dot(v, xyz[cell] - pos)

        root = brentq(radial_scalar, 0, span_s, xtol=1e-6)
        margins.append(min(root, span_s - root))
        if radial_scalar(max(0., root - .0001)) < 0 or radial_scalar(min(span_s, root + .0001)) > 0:
            raise ValueError("Independent closest-approach solve did not straddle the root")
    return {"sampled_accepted_geometric_centres": len(witnesses), "minimum_centre_clearance_from_raw_end_s": min(margins)}


def physical_masks(geometry, tiles, xy, wet, orbit, group):
    idx = np.flatnonzero(covers(geometry, tiles))
    xyz = ecef(xy[idx])
    positions, vel, acc = states(group, orbit)
    low, high = migration(xyz, positions)
    # Upper bound for d(v dot (ground-r))/dt over the sampled orbit states,
    # including the full neighbourhood; strict negativity establishes one crossing at most.
    derivative_upper = np.linalg.norm(acc, axis=1).max() * (high.max() + NEIGHBOR_BOUND_M) - (
        np.linalg.norm(vel, axis=1)**2).min()
    if derivative_upper >= 0:
        raise ValueError("Could not establish a negative closest-approach derivative")
    centre, zero = coincidences(xyz, positions, vel)
    count = tops_counts(xyz, positions, vel, (len(positions) - 1) * group["pri_seconds"])
    _, _, start, end, valid = needed_chunks(group, low, high, NEIGHBOR_BOUND_M + .2 + DELAY_MARGIN_M)
    wet_here = wet[idx]
    return {"indices": idx, "first": start, "last": end, "valid": valid, "wet": wet_here,
            "zero_centres": centre, "zero": zero, "tops": count, "derivative_upper": float(derivative_upper),
            "numeric_crossing_checks": numeric_crossing_checks(group, xyz, positions, zero[128] & valid & wet_here, orbit),
            "max_tops_pulses": int(count[0.].max())}


def azimuth_report(groups, geo, n_cells):
    plans = {}
    terms = ["range_only", "range_and_open_water_neighborhood", "range_wet_zero_doppler_centre"]
    terms += [f"range_wet_zero_doppler_{n}_pulses" for n in WINDOWS]
    terms += [f"range_wet_nominal_tops_{n}_pulses" for n in WINDOWS]
    terms += [f"range_wet_tops_128_pulses_offset_{o:+.2f}_deg" for o in POINTING_OFFSETS_DEG]
    for target in PLAN_TARGETS:
        prior = geo["options"]["2000"][str(target)]
        cubes = dict((key, np.zeros(n_cells, dtype=bool)) for key in terms)
        by_group = {}
        for g, rows in groups.items():
            cols = prior["group_details"][str(g)]["storage_columns"]
            plan = set(cols)
            retained = rows["valid"].copy()
            for i in np.flatnonzero(retained):
                retained[i] = set(range(rows["first"][i], rows["last"][i] + 1)).issubset(plan)
            wet = retained & rows["wet"]
            layers = [retained, wet, wet & rows["zero_centres"]]
            layers += [wet & rows["zero"][n] for n in WINDOWS]
            layers += [wet & (rows["tops"][0.] >= n) for n in WINDOWS]
            layers += [wet & (rows["tops"][o] >= 128) for o in POINTING_OFFSETS_DEG]
            by_group[str(g)] = {}
            for key, layer in zip(terms, layers, strict=True):
                by_group[str(g)][key] = int(np.count_nonzero(layer)) * TILE_KM2
                cubes[key][rows["indices"][layer]] = True
        total = {key: int(np.count_nonzero(value)) * TILE_KM2 for key, value in cubes.items()}
        if total["range_only"] != prior["selected_marine_km2"]:
            raise ValueError("Fixed acquisition plan does not reproduce preceding range-only geometry")
        plans[str(target)] = {"range_read_compressed_bytes": prior["compressed_bytes"],
                              "unique_polish_sea_area_km2": total, "per_group_before_deduplication_km2": by_group}
    return plans


def run(ocean_path):
    sea_source = ocean_path.read_bytes()
    plan_bytes = (RANGE_DIR / "chunk_support.json").read_bytes()
    plan = json.loads(plan_bytes)
    prior = json.loads((PREVIOUS / "coverage.json").read_bytes())
    if sha256(sea_source).hexdigest() != plan["ocean_source_sha256"]:
        raise ValueError("The fixed plan and wet-neighbourhood geometry require the same source sea mask")
    reader = Reader()
    sea = marine_polygon(json.loads(sea_source), DOMAIN)
    poland = make_valid(shape(reader.json(POLAND, 800000, params=WFS_OPTIONS)["features"][0]["geometry"]))
    entries = {r["id"]: r for r in focused(reader)}
    src = {x["group"]: x for x in prior["groups"]}
    source_geometry = {g: entries[src[g]["slc_burst"]] for g in GROUPS}
    polygons = {g: transform(segmentize(r["polygon"].intersection(sea).intersection(poland), .01), plot_project)
                for g, r in source_geometry.items()}
    a, b, c, d = unary_union(list(polygons.values())).bounds
    xs, ys = np.meshgrid(np.arange(np.floor(a / GRID_M), np.ceil(c / GRID_M)) * GRID_M + GRID_M / 2,
                         np.arange(np.floor(b / GRID_M), np.ceil(d / GRID_M)) * GRID_M + GRID_M / 2)
    xy = np.column_stack((xs.ravel(), ys.ravel()))
    half = GRID_M / 2
    tiles = box(xy[:, 0] - half, xy[:, 1] - half, xy[:, 0] + half, xy[:, 1] + half)
    # The equal-area cylindrical metric has determinant 1. Its inverse stretch is bounded by the same bound.
    open_ocean = transform(segmentize(sea, .01), plot_project).buffer(-NEIGHBOR_M * MAP_STRETCH)
    wet = covers(open_ocean, tiles)
    orbit, orbit_receipt = official_orbit()
    groups = {}
    for g in GROUPS:
        groups[g] = physical_masks(polygons[g], tiles, xy, wet, orbit, src[g])
        print(g, len(groups[g]["indices"]), groups[g]["max_tops_pulses"], flush=True)
    return {"candidate_groups": list(GROUPS), "same_take_polarization": "VV", "source_geometry_plan_sha256": sha256(plan_bytes).hexdigest(),
            "group_max_nominal_tops_consecutive_pulses": {str(g): r["max_tops_pulses"] for g, r in groups.items()},
            "group_closest_approach_derivative_upper_m2_s2": {str(g): r["derivative_upper"] for g, r in groups.items()},
            "group_independent_closest_approach_checks": {str(g): r["numeric_crossing_checks"] for g, r in groups.items()},
            "source_catalog_footprints": {str(g): {"slc_burst": r["id"], "annotation_url": r["xml"],
                                                    "cmr_time_start": r["start"].isoformat(), "cmr_time_end": r["stop"].isoformat(),
                                                    "raw_first_utc": src[g]["first_utc"], "raw_nominal_last_utc": src[g]["last_utc"],
                                                    "raw_pulses": src[g]["shape"][0], "raw_pri_seconds": src[g]["pri_seconds"]}
                                         for g, r in source_geometry.items()},
            "fully_marine_ground_neighborhood_m": NEIGHBOR_M, "azimuth_guard_pulses_per_end": GUARD_PULSES,
            "unmeasured_pulse_timing_assumption_s": SOURCE_TIME_SLACK_S,
            "nominal_symmetric_tops_steering_deg": NOMINAL_TOPS_SWING_DEG,
            "nominal_full_azimuth_beam_width_deg": NOMINAL_FULL_BEAM_DEG,
            "nominal_tops_is_uncalibrated_sensitivity": True, "cumulative_metadata_bytes": reader.used + orbit_receipt["orbit_transport_received_bytes"],
            "orbit_receipt": orbit_receipt, "fixed_range_plans": azimuth_report(groups, plan, len(xy)),
            "known_scored_detection_area_km2": None, "actual_full_echo_processed": False, "ais_positions_read": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ocean", type=Path)
    args = parser.parse_args()
    out = run(args.ocean)
    (HERE / "azimuth_support.json").write_text(json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8")
    print({k: v["unique_polish_sea_area_km2"] for k, v in out["fixed_range_plans"].items()}, flush=True)
