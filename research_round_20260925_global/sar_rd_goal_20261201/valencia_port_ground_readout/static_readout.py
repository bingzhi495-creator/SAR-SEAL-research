"""Bounded blinded readback of fixed quay geometry in the existing S1C VH window."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np
import requests
from scipy.signal import fftconvolve
from shapely.geometry import LineString, box
import zstandard

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PARENT = ROOT / "valencia_port_target_window"
sys.path[:0] = [str(PARENT), str(ROOT / "valencia_rd_footprint")]

import footprint as geo
from coverage import BUCKET, EXPECTED, Reader, packet_json
from target_window import orbit_with_body_retry
import check_baltic_echo as echo

QUAY = "https://sigapv.valenciaport.com/server/rest/services/Hosted/Muelle/FeatureServer/0/query"
CAP = 2 * 1024**2
WIDTH = 125.
PHYSICAL_NULL_OFFSETS_M = (-500, -250, 250, 500)
PSF_HALF_WIDTH_DEG = .115
BORESIGHT_MARGIN_DEG = .05
QUAY_PARAMS = {"f": "json", "where": "puerto='VLC'", "returnGeometry": "true", "outFields": "objectid",
               "outSR": 4326, "returnZ": "false", "orderByFields": "objectid ASC"}


def chart():
    for use in (True, False):
        try:
            with requests.Session() as s:
                s.trust_env = use
                with s.get(QUAY, params=QUAY_PARAMS, auth=lambda r: r, stream=True, timeout=(5, 10)) as r:
                    r.raise_for_status()
                    b = r.raw.read(180000, decode_content=True)
            body = json.loads(b)
            if (body["geometryType"] != "esriGeometryPolyline" or body["spatialReference"]["wkid"] not in (4326, 104971)
                    or body.get("exceededTransferLimit")):
                raise ValueError("Static port infrastructure did not return anonymous WGS84 polylines")
            return body["features"], len(b), sha256(b).hexdigest()
        except requests.RequestException:
            continue
    raise OSError("No anonymous fully read fixed quay layer")


def chart_points(features):
    area = box(*geo.PORT_DIAGNOSTIC_RECTANGLE)
    center = np.array([area.centroid.x, area.centroid.y])
    meter = np.array([np.cos(np.deg2rad(center[1])), 1.]) * (np.pi * geo.A / 180)
    coords = []
    lines = []
    for j, record in enumerate(features):
        for branch in record["geometry"]["paths"]:
            if len(branch) < 2:
                continue
            piece = LineString((np.array(branch)[:, :2] - center) * meter)
            for along in np.arange(WIDTH / 2, piece.length, WIDTH):
                point = np.asarray(piece.interpolate(along).coords[0]) / meter + center
                if area.bounds[0] <= point[0] <= area.bounds[2] and area.bounds[1] <= point[1] <= area.bounds[3]:
                    coords.append(point)
                    lines.append(j)
    return np.asarray(coords), np.asarray(lines)


def timed_packets(reader, receipt, row):
    url = f"{BUCKET}{geo.PRODUCT}/burst_8/zarr.json"
    head, total = reader.read(url, 32768, span=(0, 32768))
    q = list(packet_json(head.decode("ascii")))
    if len(q) < 4:
        raise ValueError("No exact initial packet support")
    i, j = receipt["selected_actual_pulse_indices"]
    gap = median(np.diff([n[0] for n in q]).tolist())
    anchor = round(q[0][0] + (i + j) / 2 * gap)
    start, stop = max(0, anchor - 170000), min(total, anchor + 170000)
    data, agreed = reader.read(url, stop - start, span=(start, stop))
    if total != agreed:
        raise ValueError("Packet archive changed during exact support reconstruction")
    base = q[0][2]["pri_count"] + i
    selected = [p for _, _, p in packet_json(data.decode("ascii")) if base <= p["pri_count"] <= base + j - i]
    actual = [geo.time_utc(s).isoformat() for s in (selected[0], selected[-1])] if selected else []
    identical = EXPECTED + ("rx_channel_id", "tx_pulse_start_freq", "tx_ramp_rate", "elevation_beam_address")
    if actual != receipt["selected_source_utc"] or len(selected) != 32:
        raise ValueError("Public timing does not match the recorded, physically preselected window")
    if any(q["pri_count"] != base + k or q["error_flag"] or not q["sync_marker_valid"] or
           any(q[key] != selected[0][key] for key in identical) for k, q in enumerate(selected)):
        raise ValueError("Selected pulses are incompatible or discontinuous")
    return selected


def iq_replay(ref, cfg, pulses):
    if sum(ref["source_object_bytes"].values()) > CAP:
        raise ValueError("Prior established waveform bundle exceeds the permitted scope")
    echo.LIMIT = CAP
    reader = echo.BoundedReader()
    root = f"{echo.PUBLIC}{geo.PRODUCT}/burst_8/echo/c/{ref['storage_slow_time_chunk']}/"
    chunk_rows, chunk_width = 89, cfg["chunk_width"]
    source = []
    for x, n in ref["source_object_bytes"].items():
        data, status = reader.read(root + str(x), max_bytes=n)
        if len(data) != n or status != 200:
            raise ValueError("Scientific object differs from established anonymous read")
        good = zstandard.ZstdDecompressor().decompress(data, max_output_size=chunk_rows * chunk_width * 8)
        source.append(np.frombuffer(good, dtype="<c8").reshape(chunk_rows, chunk_width))
    loc = ref["selected_actual_pulse_indices"][0] - ref["storage_slow_time_chunk"] * chunk_rows
    z = np.concatenate(source, axis=1)[loc:loc + 32].astype(np.complex128)
    if z.shape != (32, 3 * chunk_width) or not np.isfinite(z).all():
        raise ValueError("Previously established science window is incomplete")
    m = cfg["range_chirp_samples"]
    t = np.arange(m) * 2 * cfg["sample_spacing_m"] / geo.C
    p = pulses[0]
    chirp = np.exp(2j * np.pi * (p["tx_pulse_start_freq"] * t + .5 * p["tx_ramp_rate"] * t**2)) / np.sqrt(m)
    rc = fftconvolve(z, chirp[::-1].conj()[None], axes=1, mode="valid")
    if list(rc.shape) != ref["native_rd_shape"]:
        raise ValueError("Range support does not reproduce the actual previous source")
    return rc, reader.total


def sample(rc, lag):
    index = np.floor(lag).astype(int)
    t = np.arange(rc.shape[0])[None, :]
    frac = lag - index
    return rc[t, index] * (1 - frac) + rc[t, index + 1] * frac


def per_line(values, groups):
    ids = np.unique(groups)
    median_per_line = np.array([np.median(values[groups == i]) for i in ids])
    rng = np.random.default_rng(531)
    interval = np.quantile(np.median(rng.choice(median_per_line, size=(2000, len(ids)), replace=True), axis=1), [.025, .975])
    return {"line_count": len(ids), "positive_line_medians": int((median_per_line > 0).sum()),
            "median_of_line_medians": float(np.median(median_per_line)),
            "descriptive_95_percent_line_bootstrap": interval.tolist()}


def experiment(rc, times, orbit, coord, groups, cfg, auxiliary, ref):
    pos = orbit(times)
    velocity = orbit(times, 1)
    xyz = geo.ground_xyz(coord)
    vec = xyz[:, None] - pos[None, :]
    distance = np.linalg.norm(vec, axis=2)
    look = np.rad2deg(np.arcsin(np.einsum("ijk,jk->ij", vec, velocity / np.linalg.norm(velocity, axis=1)[:, None]) / distance))
    # Same provisional steering convention as the earlier geometry, with a robust 0.05-degree margin.
    mid_code = sum(ref["longest_interval_beam_codes"]) / 2
    center_code = sum(ref["selected_actual_beam_code_start_end"]) / 2
    command_rate = (ref["longest_interval_beam_codes"][1] - ref["longest_interval_beam_codes"][0]) / (
        (ref["longest_increasing_command_interval"][1] - ref["longest_increasing_command_interval"][0]) * cfg["pri_s"])
    rate = auxiliary["azimuth_steering_rate_degrees_per_second"]
    pointing = rate * ((center_code - mid_code) / command_rate + times - times.mean())
    nominal = np.max(abs(look - pointing), axis=1) <= PSF_HALF_WIDTH_DEG
    spac, start = cfg["sample_spacing_m"], ref["lag_bounds_predeclared"][0]
    lag = (distance - cfg["slant_origin_before_instrument_adjustments_m"]) / spac - start
    s = geo.C / 2 * auxiliary["delta_t_suppr_s"]
    bounded = (lag.min(1) >= (500. + s) / spac + 2) & (lag.max(1) < rc.shape[1] - (500. + s) / spac - 2)
    robust = bounded & (np.max(abs(look - pointing), axis=1) <= PSF_HALF_WIDTH_DEG - BORESIGHT_MARGIN_DEG)
    permitted = robust if len(np.unique(groups[robust])) >= 3 else bounded & nominal
    if not permitted.any():
        raise ValueError("No fixed published quay point survived the bound beam and observed range guards")
    d = distance[permitted]
    lag = lag[permitted]
    ids = groups[permitted]
    refphase = np.exp(1j * 4 * np.pi * auxiliary["radar_frequency_hz"] / geo.C * (d - d[:, :1]))
    w = np.hanning(32)[None, :]
    principal = -2 * auxiliary["radar_frequency_hz"] / geo.C * (d[:, -1] - d[:, 0]) / (times[-1] - times[0])
    prf = 1 / cfg["pri_s"]
    alias = (principal + prf / 2) % prf - prf / 2
    rd_keys = np.column_stack((np.rint(lag.mean(axis=1)), np.rint(alias / (prf / 32))))
    test = {"sampled_public_quay_points": len(coord), "public_chart_nominal_beam_points": int((bounded & nominal).sum()),
            "public_chart_robust_beam_points": int(robust.sum()), "evaluated_points": int(permitted.sum()),
            "distinct_numeric_range_doppler_cells": len(np.unique(rd_keys, axis=0)), "pre_aliased_doppler_hz_min_max": [float(min(principal)), float(max(principal))],
            "aliased_doppler_hz_min_max": [float(min(alias)), float(max(alias))],
            "tested_static_broadside_condition": "all three nominal biases" if np.array_equal(permitted, robust) else "nominal only",
            "shift_hypotheses_m": [-s, 0., s], "physical_range_null_offsets_m": list(PHYSICAL_NULL_OFFSETS_M), "results": {}}
    for bias in (-s, 0., s):
        read = [sample(rc, lag + (off + bias) / spac) for off in (0,) + PHYSICAL_NULL_OFFSETS_M]
        power = np.sum(w * abs(read[0])**2, axis=1)
        contrast_db = 10 * np.log10(power / np.median([np.sum(w * abs(z)**2, axis=1) for z in read[1:]], axis=0))
        centered = abs(np.sum(w * read[0] * refphase, axis=1))**2 / (w.sum() * power)
        conjugate = abs(np.sum(w * read[0] * refphase.conj(), axis=1))**2 / (w.sum() * power)
        if not np.isfinite(np.stack((contrast_db, centered, conjugate))).all():
            raise ValueError("Non-finite calibrated-static statistic")
        test["results"][f"{bias:+.4f}"] = {"range_power_db_vs_physical_local_null": per_line(contrast_db, ids),
                                              "coherence_minus_conjugate_phase": per_line(centered - conjugate, ids),
                                              "central_coherence_median": float(np.median(centered)),
                                              "conjugate_coherence_median": float(np.median(conjugate))}
    return test


def run():
    path = HERE / "static_readout.json"
    previous = (PARENT / "target_window.json").read_bytes()
    receipt = json.loads(previous)
    cfg = json.loads((ROOT / "valencia_rd_footprint" / "footprint.json").read_bytes())["groups"]["8"]
    instrument = json.loads((ROOT / "valencia_rd_footprint" / "ancillary.json").read_bytes())
    if receipt["state"] != "actual_targeted_native_rd_verified":
        raise ValueError("Static trial needs a verified preselected window")
    reader = Reader()
    with ThreadPoolExecutor(3) as pool:
        chart_job = pool.submit(chart)
        orbit_job = pool.submit(orbit_with_body_retry)
        packets = timed_packets(reader, receipt, cfg)
        features, chart_bytes, chart_hash = chart_job.result()
        orbit, states = orbit_job.result()
    time = np.array([(geo.time_utc(p) - geo.TARGET).total_seconds() for p in packets])
    p, ids = chart_points(features)
    rc, waveform_bytes = iq_replay(receipt, cfg, packets)
    actual = experiment(rc, time, orbit, p, ids, cfg, instrument, receipt)
    summary = {"source_target_sha256": sha256(previous).hexdigest(), "static_chart_url": QUAY,
               "static_chart_bytes": chart_bytes, "static_chart_sha256": chart_hash, "static_chart_feature_count": len(features),
               "static_chart_temporal_archive_verified": False, "public_metadata_bytes": states["bytes"] + reader.used + chart_bytes,
               "waveform_bytes": waveform_bytes, "source_rd_shape": list(rc.shape), "static_diagnostics": actual,
               "actual_calibrated_search_area_km2": None, "scored_area_km2": None, "ais_read": False}
    path.write_text(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(summary, flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
