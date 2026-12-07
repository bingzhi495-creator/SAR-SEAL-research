"""Test pulse-paired VV/VH on the original blind wet-grid domain."""
from argparse import ArgumentParser
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / "horten_311802_blind_water_rd"
DENSE = ROOT / "horten_311802_dense_blind_grid"
S = runpy.run_path(str(BASE / "study.py"))
A = runpy.run_path(str(BASE / "association.py"))
WINDOW = S["N"]
SHIFTS = {"same_bin_min": 0, "vv_plus_3_min": 3, "vv_minus_3_min": -3}


def trace(compressed, track, ranges):
    """Return six-control and same-frequency side contrasts on bins -9 to 9."""
    col = track[:, None] + S["LOCAL"][None, :]
    base = S["B"]
    spectra = [base["remove_geometry_phase"](
        base["interpolate_track"](compressed, col + shift),
        ranges, S["C"].TX_WAVELENGTH_M
    ) for shift in (0, *S["DRAW"])]
    power = np.asarray([np.mean(abs(spectrum)**2, axis=1) for spectrum in spectra])
    bands = np.lib.stride_tricks.sliding_window_view(power, 3, axis=1).mean(axis=2)
    indices = power.shape[1]//2 + np.arange(-9, 10) - 1
    core = bands[0, indices]
    sides = bands[1:, indices]
    displaced = bands[0, np.vstack([indices+shift for shift in base["DOPPLER_CONTROLS"]])]
    strongest = np.maximum(sides.max(axis=0), displaced.max(axis=0))
    if min(core.min(), strongest.min(), sides.min()) <= 0:
        raise ValueError("A registered contrast has zero measured power")
    return 10*np.log10(core/strongest), 10*np.log10(core/np.median(sides, axis=0))


def score(vh, vv):
    v = np.arange(3, 16)
    vh_values, vh_sides = vh[0][v], vh[1][v]
    vv_values, vv_sides = vv[0][v], vv[1][v]
    from_vh = vh_values >= vv_values
    comparisons = {
        "vh": (vh_values, vh_sides),
        "vv": (vv_values, vv_sides),
        "same_bin_max": (np.maximum(vh_values, vv_values), np.where(from_vh, vh_sides, vv_sides)),
    }
    for label, shift in SHIFTS.items():
        comparisons[label] = (np.minimum(vh_values, vv[0][v+shift]), np.minimum(vh_sides, vv[1][v+shift]))
    out = {}
    for label, (values, sides) in comparisons.items():
        winner = int(np.argmax(values))
        out[label] = float(values[winner]), float(sides[winner])
    return out


def check_opposite_bin_control():
    side = np.full(19, 10.0)
    vh = np.full(19, -3.0)
    vv = np.full(19, -3.0)
    vh[9] = vv[12] = 7.0
    got = score((vh, side), (vv, side))
    if not (got["same_bin_min"] == (-3.0, 10.0)
            and got["vv_plus_3_min"] == (7.0, 10.0)
            and got["vv_minus_3_min"] == (-3.0, 10.0)):
        raise ValueError("Shifted readout does not respect signed bin indexing")


def selections(rows, per_row):
    result = {}
    labels = list(per_row[0])
    for label in labels:
        points = [(row, *scores[label]) for row, scores in zip(rows, per_row, strict=True)]
        broad = S["suppress"]([(row, value) for row, value, _ in points if value > 0])
        strict = S["suppress"]([(row, value) for row, value, side in points if value > 0 and side >= 8.0])
        ranked = S["suppress"]([(row, value) for row, value, _ in points])
        result[label] = {"fixed_six": broad, "fixed_six_with_8db": strict,
                         "top_9": ranked[:9], "top_13": ranked[:13], "ranked": ranked}
    match_count = len(result["vh"]["fixed_six"])
    for group in result.values():
        group["at_vh_broad_count"] = group.pop("ranked")[:match_count]
    return result


def run():
    check_opposite_bin_control()
    S["B"]["verify_sign_and_periodicity"]()
    previous = json.loads((DENSE / "results.json").read_bytes())
    beam, product, baseline = S["M"]["verified_receipts"]()
    instrument = baseline["raw_native"]
    origins = baseline["origin_m"]
    echo = beam["packet_clock"]
    tail = echo["checked_offsets_from_echo_start"][2]
    context = S["ACCESS"]["Archive"](product["url"], cap=S["CAP"]+3_000_000)
    lookup = S["M"]["annotations_and_offsets"](context, product, echo, instrument["pri_s"])
    orbit, _ = S["P"]["orbit"](S["P"]["ORBIT_NAMES"][0])
    rows = []
    geometry = runpy.run_path(str(DENSE / "geometry.py"))["apply_to_grid"]
    geometry(lambda grid, _: rows.extend(grid))
    rows, columns = S["columns_for"](rows, orbit, lookup[-2], tail, instrument, origins)
    fixed = sha256(json.dumps(sorted((row.grid_id, row.start_pri) for row in rows)).encode()).hexdigest()
    locked = previous["dense_blind_receipt"]
    if len(rows) != locked["unique_centres_actually_scored"] or fixed != locked["pre_science_cell_and_window_plan_sha256"]:
        raise ValueError("New search cells differ from the previous 100 m lock")
    starts = [row.start_pri for row in rows] + [tail]
    if S["byte_budget"](lookup, starts) != locked["science"]["science_bytes"]:
        raise ValueError("The planned VH waveforms differ from the earlier dense run")
    exact_vh, vh_receipt = S["read_sections"](context, lookup, starts, tail, product)
    if vh_receipt != locked["science"]:
        raise ValueError("The actual VH waveforms differ from the locked dense run")
    print(json.dumps({"fixed_cells": len(rows), "shared_requested_pri": len(exact_vh)}), flush=True)
    provider = runpy.run_path(str(ROOT / "horten_311802_native_dualpol_access" / "probe.py"))
    exact_vv, vv_lookup, pairing = provider["load_paired"](exact_vh, lookup)
    if set(exact_vv) != set(exact_vh):
        raise ValueError("The channel comparison would have unequal PRI coverage")
    native_vh, vh_times, vh_geometry = S["decode"](exact_vh, lookup, instrument, columns)
    native_vv, vv_times, vv_geometry = S["decode"](exact_vv, vv_lookup, instrument, columns)
    del exact_vh, exact_vv
    if vh_times != vv_times:
        raise ValueError("Physical pulse clocks changed in the two decoders")
    if any(vh_geometry[k] != vv_geometry[k] for k in
           ("raw_spacing_m", "compressed_full_columns", "stored_clipped_columns")):
        raise ValueError("The two range-compressed channels have different support")
    out = {}
    for name, origin in origins.items():
        out[name] = {}
        for arm in ("tail", "main"):
            records = []
            for row in rows:
                start = tail if arm == "tail" else row.start_pri
                domain = range(start, start+WINDOW)
                ranges = S["track_for"](row, start, orbit, vh_times, instrument)
                bins = (ranges-origin)/vh_geometry["raw_spacing_m"] - columns[0]
                vh = trace(np.stack([native_vh[idx] for idx in domain]), bins, ranges)
                vv = trace(np.stack([native_vv[idx] for idx in domain]), bins, ranges)
                records.append(score(vh, vv))
            arm_selections = selections(rows, records)
            for cut, old_key in (("fixed_six","six_controls"), ("fixed_six_with_8db","six_controls_plus_fixed_8db")):
                if len(arm_selections["vh"][cut]) != locked["blind_candidates"][name][old_key][arm+"_after_nms"]:
                    raise ValueError("The single VH blind baseline changed")
            out[name][arm] = arm_selections
    choices = {name: {arm: {channel: {cut: [row.grid_id for row in candidates]
               for cut, candidates in cuts.items()} for channel, cuts in channels.items()}
               for arm, channels in arms.items()} for name, arms in out.items()}
    commit = sha256(json.dumps(choices, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    print(json.dumps({"pre_association_candidate_order_sha256": commit}), flush=True)
    left, right = map(datetime.fromisoformat, echo["packet_group_bounds_utc"])
    clock = left+(right-left)/2
    references = []

    def accept(resolve):
        east, north = A["D"].transform(*resolve(clock))
        if any(max(abs(east-row.easting_m), abs(north-row.northing_m)) <= 50 for row in rows):
            references.append((east, north))

    S["P"]["REFERENCES"]["apply_to_311802"](accept)
    if len(references) != previous["known_positive_in_wet_cells"]["100"]:
        raise ValueError("The previously covered positive reference count changed")
    matches = {name: {arm: {channel: {cut: A["match"](candidates, references) for cut, candidates in cuts.items()}
               for channel, cuts in channels.items()} for arm, channels in arms.items()} for name, arms in out.items()}
    return {
        "protocol_sha256": sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        "search_grid_sha256": fixed, "wet_cell_count": len(rows),
        "wet_cell_area_km2": sum(row.water_overlap_m2 for row in rows)/1e6,
        "pre_association_candidate_order_sha256": commit, "pairing": pairing,
        "vh_native": vh_receipt, "reference_count": len(references),
        "reference_clock_utc": clock.isoformat(), "positive_only_associations": matches,
        "independently_scoreable_water_km2": 0.0,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    summary = run()
    body = (json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()
    args.output.write_bytes(body)
    print(sha256(body).hexdigest())
