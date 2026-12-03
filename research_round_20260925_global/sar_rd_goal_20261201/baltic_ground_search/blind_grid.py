"""Read a bounded real Sentinel-1 VV window and test blind geometry-conditioned RD."""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy import signal
from shapely import box, covers, make_valid, segmentize, transform
from shapely.geometry import shape
import zstandard

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / name) for name in ("baltic_sea_chunk_support", "baltic_azimuth_support", "baltic_full64_signal_validation")]

from adjacent_echo import FAST_COLUMNS, SLOW_ROWS, exact_stock, public, utc
from azimuth_support import NOMINAL_FULL_BEAM_DEG, NOMINAL_TOPS_SWING_DEG
from chunk_support import CELL_SLACK_M, DOMAIN, GRID_M, MAP_STRETCH, POLAND, PREVIOUS, Reader, WFS_OPTIONS
from chunk_support import ecef, focused, marine_polygon, official_orbit, plot_project
from coverage import BUCKET, CLOSE, EXPECTED, PRODUCT, packet_json
from validate_bursts import ANNOTATED_GROUP_MAX, METADATA_HEAD, persist

GROUPS = (25, 31)
PULSES = 64
CELL_M = 250
NEIGHBOR_M = 800.
TIME_ERR_S = .000030
RANGE_UNCERTAINTY_M = 2000.
BEAM_CENTER_MODEL_OFFSETS_DEG = (-.05, 0., .05)
RF_CARRIER_HZ = 5.405e9
C = 299792458.
WAVE_CAP = 3 * 1024 * 1024


def actual_packets(reader, g, cfg):
    url = f"{BUCKET}{PRODUCT}/burst_{g}/zarr.json"
    first, total = reader.read(url, METADATA_HEAD, span=(0, METADATA_HEAD))
    stop = min(total, ANNOTATED_GROUP_MAX)
    remainder, size = reader.read(url, stop - METADATA_HEAD, span=(METADATA_HEAD, stop))
    if size != total:
        raise ValueError("Packet metadata changed across public reads")
    prefix = (first + remainder).decode("ascii")
    close = CLOSE.search(prefix)
    if close is None:
        raise ValueError("Exact metadata prefix does not contain the complete packet list")
    q = [p for _, _, p in packet_json(prefix[:close.start()])]
    if len(q) != cfg["shape"][0] or q[0]["pri_count"] != cfg["first_pri_count"]:
        raise ValueError("Declared complete pulse list differs from the read")
    k = SLOW_ROWS[1] * cfg["chunk_shape"][0] - PULSES // 2
    subset = q[k:k + PULSES]
    keys = EXPECTED + ("tx_pulse_start_freq", "tx_ramp_rate", "rx_channel_id", "instrument_configuration_id")
    if any(p["pri_count"] != q[0]["pri_count"] + i or not p["sync_marker_valid"] or p["error_flag"]
           or p["signal_type_name"] != "echo" or p["ssb_flag"] or any(p[key] != q[0][key] for key in keys)
           for i, p in enumerate(q)):
        raise ValueError("Pulse metadata did not admit a complete matched chirp and actual beam commands")
    address = np.array([p["azimuth_beam_address"] for p in q])
    beam_trend = np.diff(address)
    if address[-1] <= address[0] or np.any(beam_trend < 0):
        raise ValueError("Actual beam commands are not monotone in this burst")
    # Actual command progression with endpoints forced to the nominal IW angle.
    # No conversion from a beam code to an absolute angle is assumed verified.
    nominal = (2 * (address[k:k + PULSES] - address[0]) / (address[-1] - address[0]) - 1) * NOMINAL_TOPS_SWING_DEG
    aux_fields = sorted(key for key in q[0] if "word" in key.lower() or "ancillary" in key.lower())
    return k, subset, nominal, {"instrument_configuration_id": q[0]["instrument_configuration_id"],
                                "elevation_beam_addresses": sorted({p["elevation_beam_address"] for p in q}),
                                "azimuth_command_address_first_last": [int(address[0]), int(address[-1])],
                                "azimuth_command_address_min_max_sample": [int(min(address[k:k + PULSES])), int(max(address[k:k + PULSES]))],
                                "distinct_measured_azimuth_codes": len(set(address)),
                                "number_of_changes": int(np.count_nonzero(beam_trend)),
                                "ancillary_packet_field_names": aux_fields,
                                "actual_central_pulse_indices": [k, k + PULSES - 1],
                                "actual_central_pulse_first_last_utc": [utc(subset[0]).isoformat(), utc(subset[-1]).isoformat()]}


def eligible_positions(geo, wet, state, boresight, cfg):
    x0, y0, x1, y1 = geo.bounds
    x, y = np.meshgrid(np.arange(np.floor(x0 / CELL_M), np.ceil(x1 / CELL_M)) * CELL_M + CELL_M / 2,
                       np.arange(np.floor(y0 / CELL_M), np.ceil(y1 / CELL_M)) * CELL_M + CELL_M / 2)
    xy = np.column_stack((x.ravel(), y.ravel()))
    half = CELL_M / 2
    tiles = box(xy[:, 0] - half, xy[:, 1] - half, xy[:, 0] + half, xy[:, 1] + half)
    xyz = ecef(xy[covers(geo, tiles) & covers(wet, tiles)])
    positions, velocities = state
    los = xyz[:, None] - positions[None, :]
    ranges = np.linalg.norm(los, axis=2)
    spacing = C / (2 * cfg["fast_time_hz"])
    lags = (ranges - cfg["uncalibrated_zero_lag_slant_m"]) / spacing
    raw_width = cfg["chunk_shape"][1]
    lag_origin = min(FAST_COLUMNS) * raw_width
    lag_end = (max(FAST_COLUMNS) + 1) * raw_width - cfg["chirp_samples"]
    support_m = NEIGHBOR_M + CELL_SLACK_M * CELL_M / GRID_M
    guard = (support_m + RANGE_UNCERTAINTY_M + .25) / spacing + 2
    range_good = (lags.min(axis=1) - guard >= lag_origin) & (lags.max(axis=1) + guard <= lag_end)
    # Use speed unit vectors in ECEF as a nominal track frame, not recorded spacecraft attitude.
    tangent = velocities / np.linalg.norm(velocities, axis=1)[:, None]
    squint = np.rad2deg(np.arcsin(np.einsum("ijk,jk->ij", los, tangent) / ranges))
    padding = np.rad2deg(np.arcsin(support_m / (ranges - support_m))).max(axis=1) + TIME_ERR_S * (10 / 3)
    eligible = {bias: range_good & (np.max(abs(squint - boresight[None, :] - bias), axis=1) + padding
                                   <= NOMINAL_FULL_BEAM_DEG / 2)
                for bias in BEAM_CENTER_MODEL_OFFSETS_DEG}
    diagnostic = {"geometrically_wet_grid_cells": len(xyz), "range_only_grid_cells": int(range_good.sum()),
                  "range_bins_available_in_read": [lag_origin, lag_end],
                  "bias_sensitivity_nominal_ground_cells": {format(b, "+.2f"): int(v.sum()) for b, v in eligible.items()}}
    mask = eligible[0.]
    return lags[mask], ranges[mask], lag_origin, diagnostic


def read_actual(reader, stock, start, cfg):
    base = f"{public.PUBLIC}{PRODUCT}/burst_{cfg['group']}/"
    rows, cols = cfg["chunk_shape"]
    pieces = []
    for iy in SLOW_ROWS:
        chunks = []
        for ix in FAST_COLUMNS:
            expected = stock[iy, ix]
            body, status = reader.read(base + f"echo/c/{iy}/{ix}", max_bytes=expected)
            if status != 200 or len(body) != expected:
                raise ValueError("Unexpected public echo object body")
            uncompressed = zstandard.ZstdDecompressor().decompress(body, max_output_size=8 * rows * cols)
            chunks.append(np.frombuffer(uncompressed, dtype="<c8").reshape(rows, cols))
        pieces.append(np.concatenate(chunks, axis=1))
    first = start - SLOW_ROWS[0] * rows
    z = np.concatenate(pieces, axis=0)[first:first + PULSES].astype(np.complex128)
    if len(z) != PULSES or not np.isfinite(z).all() or not z.real.any() or not z.imag.any():
        raise ValueError("Bounded real VV sample window is invalid")
    return z


def power_tracks(z, pulses, cfg, lags, ranges, origin):
    tx = pulses[0]
    m = cfg["chirp_samples"]
    t = np.arange(m) / cfg["fast_time_hz"]
    chirp = np.exp(2j * np.pi * (tx["tx_pulse_start_freq"] * t + .5 * tx["tx_ramp_rate"] * t*t)) / np.sqrt(m)
    rc = signal.fftconvolve(z, chirp[::-1].conj()[None, :], axes=1, mode="valid")
    phase = (4 * np.pi * RF_CARRIER_HZ / C) * (ranges - ranges[:, :1])
    reference = np.exp(1j * phase)
    w = np.hanning(PULSES)[None, :]
    index = np.floor(lags - origin).astype(int)
    fraction = lags - origin - index
    time = np.arange(PULSES)[None, :]
    out = []
    gap_samples = round(400. / (C / (2 * cfg["fast_time_hz"])))
    for shift in (0, -gap_samples, gap_samples):
        s = index + shift
        if np.min(s) < 0 or np.max(s + 1) >= rc.shape[1]:
            raise ValueError("Ground-conditioned interpolation exceeds actual valid range bins")
        along = rc[time, s] * (1 - fraction) + rc[time, s + 1] * fraction
        incoherent = np.sum(w * abs(along)**2, axis=1)
        geometric = abs(np.sum(w * along * reference, axis=1))**2
        conjugate = abs(np.sum(w * along * reference.conj(), axis=1))**2
        out.append((incoherent, geometric / (incoherent * w.sum()), conjugate / (incoherent * w.sum())))
    if not np.isfinite(np.asarray(out)).all():
        raise ValueError("Invalid conditional coherent readouts")
    rank = (0.1, 0.5, 0.9)
    radius_gain = out[0][0] / (0.5 * (out[1][0] + out[2][0]))
    return {"blind_positions_with_real_iq_readout": len(lags), "native_range_compression_shape": list(rc.shape),
            "local_relative_range_power_ratio_db_p10_p50_p90": np.quantile(10 * np.log10(radius_gain), rank).tolist(),
            "stationary_track_coherence_p10_p50_p90": np.quantile(out[0][1], rank).tolist(),
            "conjugate_phase_control_coherence_p10_p50_p90": np.quantile(out[0][2], rank).tolist(),
            "geometry_agnostic_background_range_offsets_m": [-400, 400]}


def run(ocean):
    import coverage as source_metadata

    # Prefixes are compared to earlier science receipts; allow bounded ancillary/orbit/catalog transport separately.
    source_metadata.CAP = 7_000_000
    public_source_receipt = (PUBLIC / "baltic_full64_signal_validation" / "signal_validation.json").read_bytes()
    prior = json.loads(public_source_receipt)
    cfg = {p["group"]: p for p in json.loads((PREVIOUS / "coverage.json").read_bytes())["groups"] if p["group"] in GROUPS}
    if sorted(prior["groups"]) != [str(x) for x in GROUPS] or not prior["state"].endswith("complete"):
        raise ValueError("Need completed public ground-support ancestor receipt")
    md = Reader()
    sea = marine_polygon(json.loads(ocean.read_bytes()), DOMAIN)
    wet = transform(segmentize(sea, .01), plot_project).buffer(-NEIGHBOR_M * MAP_STRETCH)
    pol = make_valid(shape(md.json(POLAND, 800000, params=WFS_OPTIONS)["features"][0]["geometry"]))
    seen = {v["id"]: v["polygon"] for v in focused(md)}
    state, orbit_receipt = official_orbit()
    metas = {g: actual_packets(md, g, cfg[g]) for g in GROUPS}
    receipt = {"scope": "unlabeled position-conditioned real numerical RD under explicitly nominal antenna mapping",
               "source_full64_sha256": sha256(public_source_receipt).hexdigest(), "waveform_read_cap_bytes": WAVE_CAP,
               "actual_calibrated_search_km2": None, "scored_detection_area_km2": None, "ais_positions_read": 0,
               "nominal_ground_grid_m": CELL_M, "actual_angle_per_command_verified": False, "groups": {}}
    positives = {}
    for g in GROUPS:
        k, pulses, steer, details = metas[g]
        geo = transform(segmentize(seen[cfg[g]["slc_burst"]].intersection(sea).intersection(pol), .01), plot_project)
        time = [utc(p) for p in pulses]
        pos = np.stack([state(t) for t in time])
        vel = np.stack([(state(t + timedelta(milliseconds=10)) - state(t - timedelta(milliseconds=10))) / .02 for t in time])
        all_lags, ranges, lag_file_origin, summary = eligible_positions(geo, wet, (pos, vel), steer, cfg[g])
        receipt["groups"][str(g)] = dict(**details, **summary)
        if len(all_lags):
            positives[g] = (k, pulses, all_lags, ranges, lag_file_origin)
        print(g, summary, flush=True)
    stock = {g: exact_stock(md, g) for g in positives}
    budget = sum(sum(q.values()) for q in stock.values())
    if budget > WAVE_CAP:
        raise ValueError("Selected windows exceed declared public science transfer cap")
    receipt["public_metadata_bytes"] = md.used + orbit_receipt["orbit_transport_received_bytes"]
    receipt["exact_planned_waveform_bytes"] = budget
    persist(HERE / "blind_grid.json", receipt)
    public.LIMIT = WAVE_CAP
    wave = public.BoundedReader()
    for g, case in positives.items():
        k, pulses, lags, ranges, origin = case
        before = wave.total
        try:
            z = read_actual(wave, stock[g], k, cfg[g])
            result = power_tracks(z, pulses, cfg[g], lags, ranges, origin)
            receipt["groups"][str(g)].update(result, science_bytes=wave.total - before, state="real_blind_readout_verified")
            print(g, result, flush=True)
        except (ValueError, OSError, zstandard.ZstdError) as error:
            receipt["groups"][str(g)].update(state="incomplete_bounded_wave_read", error_type=type(error).__name__,
                                             science_bytes=wave.total - before)
        persist(HERE / "blind_grid.json", receipt)
    receipt["actual_science_bytes"] = wave.total
    persist(HERE / "blind_grid.json", receipt)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ocean", type=Path)
    run(cli.parse_args().ocean)
