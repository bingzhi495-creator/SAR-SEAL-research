"""Bounded blind checks of adjacent public slow-time chunks on the fixed Baltic plan."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np
from scipy.signal import fftconvolve
import zstandard

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "baltic_rf_free_coverage"))
sys.path.insert(0, str(HERE.parent / "independent_anonymous_raw_routes"))

import check_baltic_echo as public
from coverage import BUCKET, EXPECTED, LISTING, PRODUCT, Reader, packet_json, stamp, utc

GROUPS = (25, 31)
SLOW_ROWS = (7, 8)
FAST_COLUMNS = (3, 4)
NPULSES = 128
HEAD_CAP = 32768
MID_CAP = 840000
TOTAL_CAP = 6 * 1024**2
RAW_LAGS = (8293, 8804)


def exact_stock(reader, g):
    stock = reader.json(f"{LISTING}{PRODUCT}/burst_{g}/echo/c?recursive=true&limit=200", 128000)
    out = {}
    for entry in stock:
        path = entry["path"].split("/")
        if entry["type"] == "file" and int(path[-2]) in SLOW_ROWS and int(path[-1]) in FAST_COLUMNS:
            out[int(path[-2]), int(path[-1])] = int(entry["size"])
    if len(out) != len(SLOW_ROWS) * len(FAST_COLUMNS):
        raise ValueError("The public listing does not supply all eligible chunk sizes")
    return out


def central_packets(reader, group, pulse0):
    g = group["group"]
    url = f"{BUCKET}{PRODUCT}/burst_{g}/zarr.json"
    early_body, size = reader.read(url, HEAD_CAP, span=(0, HEAD_CAP))
    early = list(packet_json(early_body.decode("ascii")))
    if len(early) < 5 or early[0][2]["pri_count"] != group["first_pri_count"]:
        raise ValueError("The sampled metadata prefix disagrees with the measured starting pulse")
    length = median(np.diff([row[0] for row in early]).tolist())
    anchor = int(early[0][0] + (pulse0 + NPULSES / 2) * length)
    lo = min(max(0, anchor - MID_CAP // 2), size - MID_CAP)
    if lo < HEAD_CAP:
        raise ValueError("Mid-burst header estimate is inconsistent with the source extent")
    body, new_size = reader.read(url, MID_CAP, span=(lo, lo + MID_CAP))
    if new_size != size:
        raise ValueError("Metadata source changed length during bounded checks")
    wanted = group["first_pri_count"] + pulse0
    packets = [q[2] for q in packet_json(body.decode("ascii"))
               if wanted <= q[2]["pri_count"] < wanted + NPULSES]
    if len(packets) != NPULSES:
        raise ValueError("Bounded middle metadata range did not contain all 128 predeclared pulses")
    keys = EXPECTED + ("tx_pulse_start_freq", "tx_ramp_rate", "rx_channel_id")
    first = early[0][2]
    for i, packet in enumerate(packets):
        if (packet["pri_count"] != wanted + i or not packet["sync_marker_valid"] or packet["error_flag"]
                or packet["signal_type_name"] != "echo" or any(packet[k] != first[k] for k in keys)):
            raise ValueError("Actual headers fail clock, echo type, continuity or chirp compatibility")
    return packets, [0, HEAD_CAP - 1], [lo, lo + MID_CAP - 1]


def read_echo(reader, group, stock, pulse0):
    base = f"{public.PUBLIC}{PRODUCT}/burst_{group['group']}/"
    rows, cols = group["chunk_shape"]
    parts = []
    receipts = []
    for slow in SLOW_ROWS:
        columns = []
        for fast in FAST_COLUMNS:
            expected = stock[slow, fast]
            wire, http = reader.read(base + f"echo/c/{slow}/{fast}", max_bytes=expected)
            if len(wire) != expected:
                raise ValueError("Read science object did not match its publisher inventory")
            block = zstandard.ZstdDecompressor().decompress(wire, max_output_size=8 * rows * cols)
            columns.append(np.frombuffer(block, dtype="<c8").reshape(rows, cols))
            receipts.append({"slow_time_chunk": slow, "range_chunk": fast, "compressed_bytes": expected, "http": http})
        parts.append(np.concatenate(columns, axis=1))
    raw = np.concatenate(parts, axis=0)
    offset = pulse0 - SLOW_ROWS[0] * rows
    j0 = RAW_LAGS[0] - FAST_COLUMNS[0] * cols
    j1 = RAW_LAGS[1] - FAST_COLUMNS[0] * cols + group["chirp_samples"]
    return raw[offset:offset + NPULSES, j0:j1].astype(np.complex128), receipts


def transform(raw, group, packets):
    m = group["chirp_samples"]
    bins = RAW_LAGS[1] - RAW_LAGS[0] + 1
    if raw.shape != (NPULSES, m + bins - 1):
        raise ValueError("Declared support gives the wrong number of samples")
    valid_raw = np.isfinite(raw)
    n_invalid = np.pad(np.cumsum(~valid_raw, axis=1), ((0, 0), (1, 0)))
    support = (n_invalid[:, m:] - n_invalid[:, :-m] == 0)
    masked_raw = np.where(valid_raw, raw, 0)
    tx = packets[0]
    t = np.arange(m) / group["fast_time_hz"]
    chirp = np.exp(2j * np.pi * (tx["tx_pulse_start_freq"] * t + .5 * tx["tx_ramp_rate"] * t**2)) / np.sqrt(m)
    rc = fftconvolve(masked_raw, chirp[::-1].conj()[None], axes=1, mode="valid")
    apodized = np.where(support, rc, 0) * np.hanning(NPULSES)[:, None]
    rd = np.fft.fftshift(np.fft.fft(apodized, axis=0, norm="ortho"), axes=0)
    witnesses = [(0, 0), (NPULSES // 2 - 1, 255), (NPULSES // 2, 256), (NPULSES - 1, bins - 1)]
    time_error, doppler_error = [], []
    for az, rg in witnesses:
        time_error.append(abs(rc[az, rg] - np.vdot(chirp, masked_raw[az, rg:rg + m])))
        phase = np.exp(-2j * np.pi * (az - NPULSES // 2) * np.arange(NPULSES) / NPULSES)
        doppler_error.append(abs(rd[az, rg] - np.dot(phase, apodized[:, rg]) / np.sqrt(NPULSES)))
    rc_error = float(max(time_error) / np.max(abs(rc)))
    rd_error = float(max(doppler_error) / np.max(abs(rd)))
    if not 0 <= max(rc_error, rd_error) < 2e-12:
        raise ValueError("Adjacent-window transforms disagree with independent sums")
    complete = support.all(axis=0) & np.isfinite(rd).all(axis=0)
    verified_power = np.abs(rd[:, complete])**2
    if not verified_power.size or not verified_power.any():
        raise ValueError("No fully supported finite and nonzero RD columns")
    db = 10 * np.log10(np.maximum(verified_power / np.median(verified_power), np.finfo(float).tiny))
    return {"native_rd_shape": list(rd.shape), "masked_nonfinite_raw_samples": int((~valid_raw).sum()),
            "invalid_lag_pulse_pairs": int((~support).sum()), "all_128_pulses_supported_at_range_columns": int(complete.sum()),
            "rd_power_db_relative_to_local_median_percentiles_5_25_50_75_95": np.quantile(db, [.05, .25, .5, .75, .95]).tolist(),
            "direct_range_and_doppler_relative_error": [rc_error, rd_error]}


def witness(metadata_reader, waveform_reader, group, stock):
    g = group["group"]
    offset = SLOW_ROWS[1] * group["chunk_shape"][0] - NPULSES // 2
    packets, lead, middle = central_packets(metadata_reader, group, offset)
    raw, objects = read_echo(waveform_reader, group, stock, offset)
    diagnostics = transform(raw, group, packets)
    times = [utc(p) for p in packets]
    source_start = stamp(group["first_utc"])
    max_delta = max(abs((t - source_start).total_seconds() - (offset + i) * group["pri_seconds"])
                    for i, t in enumerate(times))
    return {"group": g, "state": "verified_adjacent_raw_blocks", "packet_ranges_exact_http_206": [lead, middle],
            "actual_pulse_indices_inclusive": [offset, offset + NPULSES - 1], "actual_utc": [times[0].isoformat(), times[-1].isoformat()],
            "max_header_offset_from_first_plus_fixed_pri_us": max_delta * 1e6, "range_lags": list(RAW_LAGS),
            "compressed_range_pulse_chunk_receipts": objects, **diagnostics}


def run():
    geom_source = (HERE.parent / "baltic_sea_chunk_support" / "chunk_support.json").read_bytes()
    plan = json.loads(geom_source)
    prior = json.loads((HERE.parent / "baltic_rf_free_coverage" / "coverage.json").read_bytes())
    groups = {g["group"]: g for g in prior["groups"]}
    for g in GROUPS:
        early_witness = plan["independent_waveform_witness_plan"][str(g)]
        if early_witness["expected_whole_window_lags"] != list(RAW_LAGS) or not set(FAST_COLUMNS).issubset(
            plan["options"]["2000"]["3000"]["group_details"][str(g)]["storage_columns"]
        ):
            raise ValueError("Adjacent-window plan disagrees with the published geometry")
    metadata = Reader()
    with ThreadPoolExecutor(max_workers=2) as pool:
        stock = dict(zip(GROUPS, pool.map(lambda g: exact_stock(metadata, g), GROUPS), strict=True))
    candidate_waveform_bytes = sum(sum(z.values()) for z in stock.values())
    upper = candidate_waveform_bytes + metadata.used + len(GROUPS) * (HEAD_CAP + MID_CAP)
    if upper > TOTAL_CAP:
        raise ValueError("Catalogued waveforms and fixed metadata ranges would exceed probe budget")
    public.LIMIT = candidate_waveform_bytes
    waveform = public.BoundedReader()
    receipts = []
    for g in GROUPS:
        begin_meta, begin_wave = metadata.used, waveform.total
        try:
            report = witness(metadata, waveform, groups[g], stock[g])
        except (OSError, ValueError, zstandard.ZstdError) as error:
            report = {"group": g, "state": "failed_bounded_probe", "failure_type": type(error).__name__, "cause": str(error)}
        report["waveform_bytes"] = waveform.total - begin_wave
        report["packet_metadata_bytes"] = metadata.used - begin_meta
        receipts.append(report)
        print(report, flush=True)
    return {"total_public_body_cap_bytes": TOTAL_CAP, "public_body_planned_upper_bound": upper,
            "public_waveform_bytes": waveform.total, "public_metadata_bytes": metadata.used,
            "public_body_total_bytes": waveform.total + metadata.used,
            "geometry_plan_sha256": sha256(geom_source).hexdigest(), "scope": "local validity of predeclared adjacent public raw blocks",
            "runs": receipts, "scored_detection_area_km2": None, "ais_positions_read": 0}


if __name__ == "__main__":
    r = run()
    (HERE / "adjacent_echo.json").write_text(json.dumps(r, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8")
