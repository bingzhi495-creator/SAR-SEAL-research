"""Geodesy-only bounds on the two already recorded Valencia S1C VH windows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import sleep
from xml.etree import ElementTree as ET

import numpy as np
import requests
from scipy.interpolate import CubicHermiteSpline
from shapely import box, covers

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
VALENCIA = PUBLIC / "s1_iw_valencia_may2025"
sys.path[:0] = [str(VALENCIA), str(PUBLIC / "baltic_rf_free_coverage")]

from coverage import equal_area, marine_polygon, stamp
from probe_echo import BoundedReader, PRODUCT, RANGE_RATIOS, headers_from_prefix, time_utc
from probe_port import BURST_COLL, CMR, IW_TIME, PORT_DIAGNOSTIC_RECTANGLE, RAW, geometry, get_json
from check_baltic_echo import PUBLIC as ECHO_BASE

ORBIT = ("https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/"
         "S1C_OPER_AUX_POEORB_OPOD_20250525T071058_V20250504T225942_20250506T005942.EOF")
ORBIT_START = stamp("2025-05-04T22:59:42Z")
ORBIT_LENGTH_S = 93600
TARGET = stamp("2025-05-05T18:01:52Z")
PORT_STEP = .0005
SEA_STEP = .002
C = 299792458.
A = 6378137.
E2 = 6.6943799901413165e-3
LAG_COUNT = 512
TIMING_GUARD = 2000.
GROUPS = (5, 8)


def exact_orbit_bytes(start, count):
    stop = start + count - 1
    expected = f"bytes {start}-{stop}/"
    providers = (ORBIT, ORBIT, ORBIT.replace("s3.us-west-2.amazonaws.com", "s3.amazonaws.com"))
    for url, use_proxy in zip(providers, (False, True, False), strict=True):
        try:
            with requests.Session() as reader:
                reader.auth = lambda r: r
                reader.trust_env = use_proxy
                with reader.get(url, stream=True, allow_redirects=False, timeout=(6, 10),
                                headers={"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"}) as response:
                    label = response.headers.get("Content-Range", "")
                    if response.status_code != 206 or not label.startswith(expected):
                        continue
                    data = response.raw.read(count)
                    etag = response.headers.get("ETag")
            break
        except (requests.Timeout, requests.ConnectionError):
            sleep(.2)
    else:
        raise OSError("No exact anonymous range from the official orbit mirror")
    if len(data) != count:
        raise ValueError("Truncated public orbit interval")
    return data, int(label[len(expected):]), label, etag


def precise_states():
    prefix, size, head, etag = exact_orbit_bytes(0, 4096)
    fraction = (TARGET - ORBIT_START).total_seconds() / ORBIT_LENGTH_S
    center = round(fraction * size)
    data, total, source_range, second_etag = exact_orbit_bytes(center - 100000, 200000)
    if size != total or etag != second_etag or b"Sentinel-1C" not in prefix or b"AUX_POEORB" not in prefix:
        raise ValueError("Unexpected platform or precise orbit file type")
    rows = []
    for node in re.findall(rb"<OSV>.*?</OSV>", data, re.S):
        x = ET.fromstring(node)
        t = stamp(x.findtext("UTC").removeprefix("UTC=") + "+00:00")
        dt = (t - TARGET).total_seconds()
        if abs(dt) > 40:
            continue
        if int(x.findtext("Absolute_Orbit")) != 2199 or x.findtext("Quality") != "NOMINAL":
            raise ValueError("Orbit vector does not match absolute orbit 2199 / NOMINAL quality")
        rows.append((dt, [float(x.findtext(k)) for k in ("X", "Y", "Z")],
                     [float(x.findtext(k)) for k in ("VX", "VY", "VZ")]))
    time, xyz, vel = zip(*rows, strict=True)
    if len(time) < 6 or time[0] > -20 or time[-1] < 20 or not np.all(np.diff(time) == 10):
        raise ValueError("Exact orbit range did not contain sufficient consecutive bracketing measurements")
    interpolated = CubicHermiteSpline(time, xyz, vel, extrapolate=False)
    return interpolated, {"source": ORBIT, "bytes": len(prefix) + len(data), "content_ranges": [head, source_range],
                          "state_vectors": len(rows), "absolute_orbit": 2199, "quality": "NOMINAL"}


def load_recorded(group, receipts):
    source = f"{ECHO_BASE}{PRODUCT}/burst_{group}/"
    r = BoundedReader()
    meta, _ = r.read(source + "echo/zarr.json", max_bytes=4096)
    shape = json.loads(meta)
    pre, _ = r.read(source + "zarr.json", size=131072)
    packets = headers_from_prefix(pre)
    first = packets[0]
    times = [time_utc(x) for x in packets]
    previous = receipts[group]
    if [times[i].isoformat() for i in (0, -1)] != previous["first_last_utc"] or len(packets) != 32:
        raise ValueError("Exact group header clock disagrees with the successful real science-window receipt")
    columns = shape["chunk_grid"]["configuration"]["chunk_shape"][1]
    lag = previous["echo_chunks"][0]["chunk"][1] * columns
    if previous["compiled_complex_shape"] != [32, LAG_COUNT] or [x["chunk"] for x in previous["echo_chunks"]] != [[0, 2], [0, 3]]:
        raise ValueError("Recorder did not use the established contiguous near-center range-lag slice")
    sampling = 4 * 37.53472224e6 * RANGE_RATIOS[first["range_decimation"]]
    origin = C / 2 * (first["rank"] * first["pri"] + first["swst"])
    spacing = C / (2 * sampling)
    address = [x["azimuth_beam_address"] for x in packets]
    return {"previous_asf_id": previous["asf_granule"], "group": group, "absolute_valid_lags": [lag, lag + LAG_COUNT - 1],
            "nominal_recorded_range_m": [origin + lag * spacing, origin + (lag + LAG_COUNT - 1) * spacing],
            "slant_origin_before_instrument_adjustments_m": origin, "rank": first["rank"], "swst_s": first["swst"],
            "actual_pulses_utc": [x.isoformat() for x in times], "pri_s": first["pri"], "sample_spacing_m": spacing,
            "raw_samples_per_pulse": shape["shape"][1], "chunk_width": columns, "range_chirp_samples": round(sampling * first["tx_pulse_length"]),
            "instrument_configuration_id": first["instrument_configuration_id"], "elevation_beam_code": first["elevation_beam_address"],
            "azimuth_beam_command_codes": address, "public_metadata_bytes": r.total, "public_science_bytes_read_again": 0}


def ground_xyz(coords):
    lon, lat = np.deg2rad(coords).T
    n = A / np.sqrt(1 - E2 * np.sin(lat)**2)
    return np.column_stack((n * np.cos(lat) * np.cos(lon), n * np.cos(lat) * np.sin(lon), n * (1 - E2) * np.sin(lat)))


def cells(polygon, delta):
    a, b, c, d = polygon.bounds
    x, y = np.meshgrid(np.arange(np.floor(a / delta), np.ceil(c / delta)) * delta + delta / 2,
                       np.arange(np.floor(b / delta), np.ceil(d / delta)) * delta + delta / 2)
    xy = np.column_stack((x.ravel(), y.ravel()))
    h = delta / 2
    tiles = box(xy[:, 0] - h, xy[:, 1] - h, xy[:, 0] + h, xy[:, 1] + h)
    # Any intersecting cell covers the outline, so a zero permissive count also excludes its boundaries.
    from shapely import intersects
    edge = intersects(polygon, tiles)
    points = xy[edge]
    complete = covers(polygon, tiles[edge])
    extent = equal_area(points + h) - equal_area(points - h)
    square_km = np.prod(extent, axis=1) / 1e6
    chord_bound_m = A / np.sqrt(1 - E2) * np.deg2rad(delta / np.sqrt(2))
    return ground_xyz(points), square_km, complete, chord_bound_m


def distances(points, positions):
    lo = np.empty(len(points))
    hi = np.empty(len(points))
    for first in range(0, len(points), 1024):
        use = slice(first, first + 1024)
        r = np.linalg.norm(points[use, None, :] - positions[None, :, :], axis=2)
        lo[use] = r.min(axis=1)
        hi[use] = r.max(axis=1)
    return lo, hi


def overlap(domain, positions, band, ground_step):
    ecef, area, whole, cell = cells(domain, ground_step)
    lo, hi = distances(ecef, positions)
    low, high = band
    possible = (hi + cell >= low - TIMING_GUARD) & (lo - cell <= high + TIMING_GUARD)
    nominal = whole & (lo - cell >= low) & (hi + cell <= high)
    guarded = whole & (lo - cell >= low + TIMING_GUARD) & (hi + cell <= high - TIMING_GUARD)
    # The last criterion intentionally collapses if the 2 km guard exceeds the recorded half-band.
    bbox = [float(lo.min() - cell), float(hi.max() + cell)]
    gap = max(0., low - bbox[1], bbox[0] - high)
    return {"range_envelope_with_cell_slack_m": bbox, "minimum_possible_separation_from_recorded_band_m": gap,
            "grid_step_degrees": ground_step, "all_intersecting_tiles": len(lo), "nominal_all_pulse_whole_cells": int(nominal.sum()),
            "nominal_all_pulse_whole_cells_km2": float(area[nominal].sum()),
            "possible_any_pulse_with_two_km_slack_cells": int(possible.sum()),
            "possible_any_pulse_upper_area_km2": float(area[possible].sum()),
            "whole_cells_supported_under_every_two_km_shift": int(guarded.sum())}


def load_polygons():
    raw, raw_receipt = get_json(CMR, 200000, {"provider": "ASF", "producer_granule_id": RAW})
    catalog, burst_receipt = get_json(CMR, 250000, {"collection_concept_id": BURST_COLL, "temporal": ",".join(IW_TIME),
                                                "bounding_box": "-0.42,39.39,-0.21,39.52", "page_size": 25})
    parent, = [row for row in raw["feed"]["entry"] if row["id"] == "G3522241517-ASF"]
    keep = {row["id"]: geometry(row).intersection(geometry(parent)) for row in catalog["feed"]["entry"]
            if row["id"] in {"G3522283249-ASF", "G3522283156-ASF"}}
    if len(keep) != 2:
        raise ValueError("Same-pass CMR ASF footprint binding failed")
    return keep, raw_receipt["bytes"] + burst_receipt["bytes"]


def run(ocean):
    s5 = (VALENCIA / "echo_receipt.json").read_bytes()
    s8 = (VALENCIA / "echo_whole_nominal_port.json").read_bytes()
    previous = {5: json.loads(s5)["decoded"][0], 8: json.loads(s8)}
    with ThreadPoolExecutor(4) as workers:
        orbit_future = workers.submit(precise_states)
        cmr_future = workers.submit(load_polygons)
        raw = dict(zip(GROUPS, workers.map(lambda g: load_recorded(g, previous), GROUPS), strict=True))
        orbit, orbit_receipt = orbit_future.result()
        index, catalog_bytes = cmr_future.result()
    port = box(*PORT_DIAGNOSTIC_RECTANGLE)
    sea_source = ocean.read_bytes()
    water = marine_polygon(json.loads(sea_source), box(-4., 38., 1., 41.5))
    auxiliary = (HERE / "ancillary.json").read_bytes()
    delta_time = json.loads(auxiliary)["delta_t_suppr_s"] * C / 2
    rows = {}
    for g, meta in raw.items():
        dt = np.array([(stamp(t) - TARGET).total_seconds() for t in meta["actual_pulses_utc"]])
        positions = orbit(dt)
        # Deliberate sensitivity to the packet timestamp being receive-side versus propagation midpoint.
        positions_mid = orbit(dt - meta["rank"] * meta["pri_s"] / 2)
        if not np.isfinite(positions_mid).all():
            raise ValueError("Precise orbit does not cover the exact pulse and propagation midpoint")
        time_bound = float(np.linalg.norm(positions - positions_mid, axis=1).max())
        domain = index[meta["previous_asf_id"]]
        # All actual timestamps bound the pulse span; the diagnostic source footprint is an uncalibrated clip.
        port_range = overlap(port, positions, meta["nominal_recorded_range_m"], PORT_STEP)
        port_open = overlap(port.intersection(water), positions, meta["nominal_recorded_range_m"], PORT_STEP)
        open_water = overlap(domain.intersection(water).difference(port), positions, meta["nominal_recorded_range_m"], SEA_STEP)
        alt = [v + delta_time for v in meta["nominal_recorded_range_m"]]
        port_shifted = overlap(port, positions_mid, alt, PORT_STEP)
        lo, hi = port_range["range_envelope_with_cell_slack_m"]
        spacing = meta["sample_spacing_m"]
        start = int(np.floor((lo - TIMING_GUARD - meta["slant_origin_before_instrument_adjustments_m"]) / spacing)) - 1
        stop = int(np.ceil((hi + TIMING_GUARD - meta["slant_origin_before_instrument_adjustments_m"]) / spacing)) + 1
        raw_interval = [start, stop + meta["range_chirp_samples"] - 1]
        inside = raw_interval[0] >= 0 and raw_interval[-1] < meta["raw_samples_per_pulse"]
        rows[str(g)] = {**meta, "port_full_rect": port_range, "port_wet_proxy": port_open, "offshore_nominal_asf_wet_proxy": open_water,
                        "port_full_rect_plus_suppression_and_midpoint_sensitivity": port_shifted,
                        "receive_vs_propagation_midpoint_distance_change_upper_m": time_bound,
                        "prospective_full_port_range_only_raw_indices_with_two_km_guard": raw_interval,
                        "full_port_range_interval_available_on_this_burst": inside,
                        "prospective_full_port_range_only_chunk_columns": list(range(raw_interval[0] // meta["chunk_width"],
                                                                                   raw_interval[-1] // meta["chunk_width"] + 1)) if inside else None}
        print(g, {"recorded_range": meta["nominal_recorded_range_m"], "port_range": [lo, hi],
                  "offshore_nominal_km2": open_water["nominal_all_pulse_whole_cells_km2"],
                  "range_only_port_columns": rows[str(g)]["prospective_full_port_range_only_chunk_columns"]}, flush=True)
    return {"groups": rows, "orbit": orbit_receipt, "catalog_metadata_bytes": catalog_bytes,
            "recorded_echo_receipt_sha256": [sha256(s).hexdigest() for s in (s5, s8)], "natural_earth_ocean_sha256": sha256(sea_source).hexdigest(),
            "matched_instrument_auxiliary_summary_sha256": sha256(auxiliary).hexdigest(),
            "timing_guard_m": TIMING_GUARD, "suppression_only_sensitivity_scale_m": delta_time,
            "actual_calibrated_search_area_km2": None, "actual_scored_area_km2": None, "ais_read": False,
            "new_science_bytes": 0, "beam_angles_calibrated": False, "full_search_performed": False}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ocean", type=Path)
    summary = run(cli.parse_args().ocean)
    (HERE / "footprint.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8")
