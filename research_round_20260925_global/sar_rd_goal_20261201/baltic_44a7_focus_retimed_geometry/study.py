"""Measure candidate retiming in 44A7/103D using only public geometry and packet headers."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ANCESTOR = PUBLIC / "baltic_44a7_measured_focused_lineage"
PAGE = 64
STEP = 250
GATE = 108
AREA_PER_PIXEL = 12.5**2 / 1e6
SKEWS = (("minus_75_ms", -.075), ("nominal", 0), ("plus_75_ms", .075))
BRANCHES = ("original_window", "original_measured_window_starts", "any_window_within_recorded_object_row",
            "any_window_in_group")


def read(path):
    return json.loads(path.read_bytes())


def message(text):
    print(text, file=sys.stderr, flush=True)


def insist(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def load_pixels(geo_input, kit_path, coverage):
    validator = runpy.run_path(str(PUBLIC / "baltic_44a7_offline_blind_review" / "validate.py"))
    corpus_digest, kit = validator["kit"](kit_path)
    focus = runpy.run_path(str(coverage["FOCUS"] / "study.py"))
    parent, provenance, pol = coverage["product_metadata"]("103D", focus)
    insist(parent.endswith("_44A7.SAFE"), "Focused image parent is not 44A7")
    raster = defaultdict(list)
    for tile in geo_input["lattice_tiles"]:
        bitfield, count = kit["103D/" + tile["key"]]
        if not count:
            continue
        mask = np.unpackbits(np.frombuffer(bitfield, dtype=np.uint8), bitorder="little").astype(bool)
        geographic, wet = focus["ground_points"](geo_input, tile)
        insist(np.all(~mask | wet.ravel()), "Valid image pixel falls outside ordinary water mask")
        points = geographic[mask[wet.ravel()]]
        y, x = np.unravel_index(np.flatnonzero(mask), (320, 320))
        cells = np.c_[tile["grid_x"] * 16 + x // 20, tile["grid_y"] * 16 + 15 - y // 20]
        clocks = []
        for row in pol.values():
            source_pixels = row["geo"].points(points)
            insist(np.all(coverage["is_iw3"](source_pixels, row["bounds"])),
                   "Existing 103D observation contains non-IW3 pixels")
            clocks.append(row["times"](source_pixels))
        clock_matrix = np.column_stack(clocks)
        insist(np.isfinite(clock_matrix).all(), "Unknown time in an observed pixel")
        for key in np.unique(cells, axis=0):
            keep = np.all(cells == key, axis=1)
            raster[tuple(map(int, key))] = clock_matrix[keep]
    insist(sum(len(row) for row in raster.values()) == 1_140_711, "Focused scope changed")
    return raster, {"raw_parent": parent, "manifest": provenance, "offline_corpus_sha256": corpus_digest}


def measured_group(chart):
    cross = runpy.run_path(str(PUBLIC / "baltic_44a7_cross_group_alarm_union" / "study.py"))
    search = runpy.run_path(str(cross["G1"] / "study.py"))
    extension = runpy.run_path(str(cross["G4"] / "study.py"))
    prior = runpy.run_path(str(search["EARLIER"] / "study.py"))
    geo, _, native, prod, _, grid, origin, sizes, *tail = cross["retry"](
        extension["admission"], search, prior, chart)
    # Reuse the historical measurement plan only. The candidate gate below is independent.
    original_support = search["native_support"](geo, native, prod, grid, origin, 6.0)
    stripes, _ = extension["choose"](search, native, original_support, sizes)
    saved = read(cross["G4"] / "prelock.json")["registered_stripes"]
    insist(set(saved) == {str(item[0]) for item in stripes}, "Fourth-group recorded stripe inventory changed")
    previous = {}
    object_rows = {}
    for stripe, cells, _, starts, objects, byte_count in stripes:
        proof = saved[str(stripe)]
        insist(search["fingerprint"](sorted(cells.items())) == proof["geometry_and_native_window_sha256"]
               and [list(key) for key in sorted((y, z, sizes[y, z]) for y, z in objects)] == proof["object_bytes"]
               and byte_count == proof["compressed_echo_bound"], "Group 4 removed or changed historical cells")
        previous.update({key: (stripe, row[0]) for key, row in cells.items()})
        object_rows[stripe] = {"starts": starts, "object_rows": sorted({y for y, _ in objects})}
    insist(len(previous) == 6_602, "Expected exact original union of two measured stripes")
    return geo, native, prod, origin, previous, object_rows


def rolling(array, upper):
    filter_fn = maximum_filter1d if upper else minimum_filter1d
    # A width-64 symmetric filter centered at column 32 covers columns 0..63.
    return filter_fn(array, size=PAGE, axis=-1, mode="nearest")[..., PAGE // 2:array.shape[-1] - 31]


def occurrence(intervals, lows, highs, skew):
    if len(intervals) == 0:
        return 0, 0
    counts = (np.searchsorted(highs, intervals[:, 1] - skew, side="right")
              - np.searchsorted(lows, intervals[:, 0] - skew, side="left"))
    # The latest interval that starts before a pixel's first polarization clock
    # has the latest possible end among admissible intervals.
    candidates = np.searchsorted(intervals[:, 0], lows + skew, side="right") - 1
    union = (candidates >= 0) & (intervals[np.maximum(candidates, 0), 1] >= highs + skew)
    return int(np.max(counts)), int(union.sum())


def phase_support(geo, native, prod, origin, coordinates, stripes):
    q = native["q"]
    receive = native["t"]
    rank = q["rank"] * q["pri"]
    gx = coordinates[:, 0, None] * STEP + np.array([0, 0, STEP, STEP])
    gy = coordinates[:, 1, None] * STEP + np.array([0, STEP, 0, STEP])
    points = geo.xyz(*geo.inverse(gx, gy))
    ranges, alpha = geo.two_way(prod["orbit"], points, receive - rank)
    ranges_alt, alpha_alt = geo.two_way(prod["orbit"], points, receive - rank - q["swst"])
    start = np.arange(len(receive) - PAGE + 1)
    relative = prod["sweep"] * (receive - (receive[0] + (len(receive)-1) * q["pri"] / 2))
    measured_min = np.minimum(ranges.min(axis=1), ranges_alt.min(axis=1))
    measured_max = np.maximum(ranges.max(axis=1), ranges_alt.max(axis=1))
    lower_gate = np.floor((rolling(measured_min, False) - origin) / native["dr"]) - 1
    upper_gate = np.ceil((rolling(measured_max, True) - origin) / native["dr"]) + 1
    stride = native["block_shape"][1]
    stripe_start = (stripes * stride)[:, None]
    stripe_stop = np.minimum((stripes + 3) * stride, native["cols"])[:, None] - native["chirp"]
    in_stripe = (lower_gate - GATE >= stripe_start) & (upper_gate + GATE <= stripe_stop)
    alpha_lo = np.minimum(alpha.min(axis=1), alpha_alt.min(axis=1)) - relative
    alpha_hi = np.maximum(alpha.max(axis=1), alpha_alt.max(axis=1)) - relative
    band_low, band_high = prod["minus_6dB"]
    beam = (rolling(alpha_lo, False) >= band_low + .05) & (rolling(alpha_hi, True) <= band_high - .05)
    geodetic = np.deg2rad(np.asarray(geo.inverse(*(coordinates * STEP + STEP / 2).T)).T)
    lon, lat = geodetic.T
    normal = np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
    center = geo.xyz(*geo.inverse(*(coordinates * STEP + STEP / 2).T))
    middle = (receive[start] + receive[start + PAGE - 1]) / 2 - rank
    look = prod["orbit"](middle)[None, :, :] - center[:, None, :]
    incidence = np.rad2deg(np.arccos(np.clip(
        np.einsum("nkj,nj->nk", look, normal) / np.linalg.norm(look, axis=-1), -1, 1)))
    good_incidence = (incidence >= 29.1) & (incidence <= 46.0)
    return in_stripe, beam, good_incidence, incidence


def run(chart, geometry_path, kit):
    coverage = runpy.run_path(str(ANCESTOR / "study.py"))
    message("Starting public 103D mask and original measured 44A7 G4 planning metadata.")
    with ThreadPoolExecutor(2) as workers:
        focused_input = workers.submit(load_pixels, read(geometry_path), kit, coverage)
        geo, native, prod, origin, previous, objects = measured_group(chart)
        pixels, provenance = focused_input.result()
    insist(set(pixels) <= set(previous), "A focus cell lies outside the frozen measured footprint")
    receive = native["t"]
    starts = np.arange(len(receive) - PAGE + 1)
    windows = np.column_stack((receive[starts], receive[starts + PAGE - 1]))
    k = native["q"]
    good_clock = np.all(np.lib.stride_tricks.sliding_window_view(
        abs(np.diff(receive) - k["pri"]) <= 1 / 65536, PAGE - 1), axis=-1)
    in_one_row = starts // native["block_shape"][0] == (starts + PAGE - 1) // native["block_shape"][0]
    original_reception = [np.array(sorted(original["starts"])) for original in objects.values()]
    insist(all(np.all(good_clock[original]) for original in original_reception), "Old windows have an invalid packet")
    results = {name: {mode: {clock: Counter() for clock, _ in SKEWS}
                     for mode in ("stripe_and_incidence", "plus_beam")} for name in BRANCHES}
    window_availability = {mode: Counter() for mode in ("stripe_and_incidence", "plus_beam")}
    fixed_cells = sorted(pixels)
    total_incidence = [180., 0.]
    max_pol_clock_delta = 0.
    clock_in_group = 0
    message(f"Testing continuous 64-pulse candidates at {len(fixed_cells)} observed 103D cells.")
    for first_cell in range(0, len(fixed_cells), 48):
        cells = fixed_cells[first_cell:first_cell + 48]
        stripe_and_start = np.array([previous[cell] for cell in cells])
        sides, beam, incidence_gate, incidence = phase_support(
            geo, native, prod, origin, np.array(cells), stripe_and_start[:, 0])
        total_incidence[0] = min(total_incidence[0], float(incidence.min()))
        total_incidence[1] = max(total_incidence[1], float(incidence.max()))
        for i, cell in enumerate(cells):
            group, original = stripe_and_start[i]
            paired_clocks = pixels[cell]
            max_pol_clock_delta = max(max_pol_clock_delta, float(np.abs(np.diff(paired_clocks, axis=1)).max()))
            lows, highs = paired_clocks.min(axis=1), paired_clocks.max(axis=1)
            order = np.lexsort((highs, lows))
            lows, highs = lows[order], highs[order]
            insist(np.all(np.diff(highs) >= 0), "Polarization times are not identically ordered")
            insist(max_pol_clock_delta < np.min(windows[:, 1] - windows[:, 0]),
                   "Polarization time separation exceeds the minimum candidate interval")
            clock_in_group += occurrence(np.array([[receive[0], receive[-1]]]), lows, highs, 0)[0]
            previously_read = np.isin(starts // native["block_shape"][0], objects[group]["object_rows"])
            branches = (starts == original, np.isin(starts, objects[group]["starts"]),
                        in_one_row & previously_read, np.ones(len(starts), bool))
            for mode, engineering_support in (("stripe_and_incidence", sides[i] & incidence_gate[i]),
                    ("plus_beam", sides[i] & incidence_gate[i] & beam[i])):
                legal = engineering_support & good_clock
                for name, candidate in zip(BRANCHES, branches, strict=True):
                    options = windows[legal & candidate]
                    window_availability[mode][name] += len(options)
                    for clock, delta in SKEWS:
                        one, union = occurrence(options, lows, highs, delta)
                        results[name][mode][clock].update(best_per_cell_pixels=one, any_window_pixels=union,
                                                         cells_nonzero=bool(union))
        if first_cell % 960 == 0:
            message(f"Checked {first_cell + len(cells)}/{len(fixed_cells)} cells.")
    for branch in results.values():
        for mode in branch.values():
            for clock in mode.values():
                clock.update(best_per_cell_km2=clock["best_per_cell_pixels"] * AREA_PER_PIXEL,
                             any_window_km2=clock["any_window_pixels"] * AREA_PER_PIXEL)
    insist(results["original_window"]["plus_beam"]["nominal"]["any_window_pixels"] == 0,
           "Original zero literal clock overlap failed to reproduce")
    return {"scope": provenance, "selected_103d_pixels": sum(map(len, pixels.values())),
            "occupied_103d_250_m_cells": len(fixed_cells), "group_packet_span_diagnostic_both_pols": clock_in_group,
            "legal_group_start_samples": int(good_clock.sum()),
            "max_vv_vh_zero_doppler_clock_disagreement_s": max_pol_clock_delta,
            "incidence_min_max_at_cell_centres_degrees": total_incidence,
            "available_cell_window_pairs": window_availability, "comparisons": results,
            "protocol_sha256": sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
            "original_measured_spatial_cells": len(previous), "new_echo_measurement_bytes": 0,
            "ais_or_alarm_rows_read": 0, "new_scoring_area_km2": 0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ocean", type=Path)
    parser.add_argument("local_geometry", type=Path)
    parser.add_argument("offline_kit", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.ocean, args.local_geometry, args.offline_kit),
                     indent=2, sort_keys=True, allow_nan=False))
