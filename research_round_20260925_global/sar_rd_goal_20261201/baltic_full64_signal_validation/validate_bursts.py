"""Read and process the fixed two-burst anonymous RFInject signal plan in memory."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from itertools import product
import json
from math import ceil
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import requests
from scipy import fft, signal
from urllib3.exceptions import HTTPError
import zstandard

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "baltic_rf_free_coverage"
RANGE = HERE.parent / "baltic_sea_chunk_support"
sys.path.insert(0, str(PREVIOUS))
sys.path.insert(0, str(HERE.parent / "independent_anonymous_raw_routes"))

import check_baltic_echo as source
from coverage import BUCKET, CLOSE, EXPECTED, LISTING, PRODUCT, Reader, packet_json, stamp, utc

GROUPS = (25, 31)
SIGNAL_BYTES = 81_558_617
WINDOW_PULSES = 64
METADATA_HEAD = 16384
ANNOTATED_GROUP_MAX = 2_850_000
MAX_TIME_MODEL_S = .000030
CORRELATION_WITNESS_ERROR = 2e-5


def inventory(reader, g, plan, group):
    listing = reader.json(f"{LISTING}{PRODUCT}/burst_{g}/echo/c?recursive=true&limit=200", 100_000)
    items = {tuple(map(int, x["path"].split("/")[-2:])): int(x["size"]) for x in listing if x["type"] == "file"}
    nominal_chunks = tuple(ceil(n / n_chunk) for n, n_chunk in zip(group["shape"], group["chunk_shape"], strict=True))
    if set(items) != set(product(range(nominal_chunks[0]), range(nominal_chunks[1]))) or min(items.values()) <= 0:
        raise ValueError("Publisher inventory does not identify the exact expected Zarr grid")
    index = plan["range_axis_storage_inventory"][str(g)]
    if [sum(items[y, x] for y in range(nominal_chunks[0])) for x in range(nominal_chunks[1])] != index[
        "column_compressed_bytes_over_all_slow_time"
    ]:
        raise ValueError("Publisher inventory differs from the established byte plan")
    return items


def collect_packet_metadata(reader, group):
    g = group["group"]
    root = f"{BUCKET}{PRODUCT}/burst_{g}/"
    header = reader.json(root + "echo/zarr.json", 8192)
    codec_names = [x["name"] for x in header["codecs"]]
    if (header["shape"] != group["shape"] or header["chunk_grid"]["configuration"]["chunk_shape"] != group["chunk_shape"]
            or header["zarr_format"] != 3 or header["data_type"] != "complex64" or codec_names != ["bytes", "zstd"]
            or header["codecs"][0]["configuration"]["endian"] != "little"):
        raise ValueError("Publisher declaration changed science array layout or codec")
    lead, total = reader.read(root + "zarr.json", METADATA_HEAD, span=(0, METADATA_HEAD))
    if not total > METADATA_HEAD:
        raise ValueError("Unexpected packet annotation size")
    stop = min(total, ANNOTATED_GROUP_MAX)
    remaining, agreed = reader.read(root + "zarr.json", stop - METADATA_HEAD, span=(METADATA_HEAD, stop))
    if agreed != total:
        raise ValueError("Packet annotation changed length between exact HTTPS reads")
    prefix = (lead + remaining).decode("ascii")
    close = CLOSE.search(prefix)
    if close is None:
        raise ValueError("Bounded header read did not reach the published end of the pulse list")
    segments = list(packet_json(prefix[:close.start()]))
    if len(segments) != group["shape"][0] or prefix[segments[-1][1]:close.start()].strip():
        raise ValueError("Full packet annotation pulse count does not match the complex science array")
    q = [x[2] for x in segments]
    first = q[0]
    zero_clock = utc(first)
    if first["pri_count"] != group["first_pri_count"] or zero_clock != stamp(group["first_utc"]):
        raise ValueError("Full annotation and previous independent start packet disagree")
    if (first["samples_per_line"] != group["shape"][1] or first["swath_number"] - 9 != int(group["swath"][-1])
            or first["pri"] != group["pri_seconds"] or group["chirp_samples"] != round(group["fast_time_hz"] * first["tx_pulse_length"])):
        raise ValueError("Pulse metadata and the precommitted matched filter disagree")
    keys = EXPECTED + ("tx_pulse_start_freq", "tx_ramp_rate", "rx_channel_id")
    timestamps = [utc(p) for p in q]
    seconds = np.array([(time - zero_clock).total_seconds() for time in timestamps])
    offset = seconds - np.arange(len(q)) * first["pri"]
    valid = np.array([p["pri_count"] == first["pri_count"] + i and p["sync_marker_valid"] and not p["error_flag"]
                      and p["signal_type_name"] == "echo" and all(p[k] == first[k] for k in keys)
                      for i, p in enumerate(q)])
    valid &= (abs(offset) <= MAX_TIME_MODEL_S) & np.r_[True, np.diff(seconds) > 0]
    t = np.arange(group["chirp_samples"]) / group["fast_time_hz"]
    reference = np.exp(2j * np.pi * (first["tx_pulse_start_freq"] * t + .5 * first["tx_ramp_rate"] * t**2)) / np.sqrt(len(t))
    summary = {"complete_pulse_annotation_prefix_bytes_read": stop, "packet_annotation_object_declared_bytes": total,
               "annotated_pulse_count": len(q),
               "valid_contiguous_echo_packets": int(valid.sum()), "pri_declared_seconds": first["pri"],
               "time_first_last_utc": [timestamps[0].isoformat(), timestamps[-1].isoformat()],
               "timing_error_from_constant_pri_max_us": float(np.max(abs(offset)) * 1e6),
               "interval_error_from_constant_pri_max_us": float(np.max(abs(np.diff(seconds) - first["pri"])) * 1e6),
               "timestamp_gating_tolerance_us": MAX_TIME_MODEL_S * 1e6}
    return valid, reference, summary


def retrieve(g, y, x, length, shape, nominal):
    reader = source.BoundedReader()
    try:
        wire, http = reader.read(f"{source.PUBLIC}{PRODUCT}/burst_{g}/echo/c/{y}/{x}", max_bytes=length)
        if http != 200 or len(wire) != length:
            raise ValueError("Public echo object did not match its declared byte extent")
        blob = zstandard.ZstdDecompressor().decompress(wire, max_output_size=8 * nominal[0] * nominal[1])
        options = set(product((nominal[0], shape[0]), (nominal[1], shape[1])))
        found = [d for d in options if len(blob) == 8 * d[0] * d[1]]
        if len(found) != 1:
            raise ValueError("Chunk did not decode to the declared or clipped edge shape")
        raw = np.frombuffer(blob, dtype="<c8").reshape(found[0])[:shape[0], :shape[1]]
        return raw, {"state": "read_decoded", "bytes": reader.total, "decoded_samples": raw.size}
    except (OSError, ValueError, requests.RequestException, HTTPError, zstandard.ZstdError) as error:
        return None, {"state": "failed", "bytes": reader.total, "error_type": type(error).__name__}


def acquire(g, group, stock, workers):
    rows, cols = group["shape"]
    yr, xr = group["chunk_shape"]
    raw = np.full((rows, cols), complex(np.nan, np.nan), dtype=np.complex64)
    receipts = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {}
        for (y, x), length in sorted(stock.items()):
            ylim, xlim = slice(y * yr, min((y + 1) * yr, rows)), slice(x * xr, min((x + 1) * xr, cols))
            shape = (ylim.stop - ylim.start, xlim.stop - xlim.start)
            future = pool.submit(retrieve, g, y, x, length, shape, (yr, xr))
            tasks[future] = (y, x, ylim, xlim)
        for future in as_completed(tasks):
            y, x, ylim, xlim = tasks[future]
            data, summary = future.result()
            receipts[y, x] = summary
            if data is not None:
                raw[ylim, xlim] = data
            done = len(receipts)
            if done % 32 == 0:
                verified = sum(q["state"] == "read_decoded" for q in receipts.values())
                print(f"group {g}: {verified}/{done} read and decoded", flush=True)
    return raw, receipts


def compress(raw, header_mask, chirp):
    rows, samples = raw.shape
    lags = samples - len(chirp) + 1
    rc = np.empty((rows, lags), dtype=np.complex64)
    support = np.empty((rows, lags), dtype=bool)
    usable_raw = np.isfinite(raw)
    nonzero_line = np.any((raw != 0.) & usable_raw, axis=1)
    complete_raw_lines = usable_raw.all(axis=1) & nonzero_line
    kernel = chirp.astype(np.complex64)[::-1].conj()[None, :]
    for a in range(0, rows, 48):
        slab = slice(a, a + 48)
        finite = usable_raw[slab]
        repeated = np.pad(np.cumsum(~finite, axis=1, dtype=np.int32), ((0, 0), (1, 0)))
        complete = repeated[:, len(chirp):] == repeated[:, :-len(chirp)]
        rc[slab] = signal.fftconvolve(np.where(finite, raw[slab], 0.), kernel, mode="valid", axes=1)
        support[slab] = complete & (header_mask[slab] & nonzero_line[slab])[:, None] & np.isfinite(rc[slab])
    choices = [(i, j) for i in (0, rows // 3, rows // 2, rows - 1) for j in (0, lags // 3, lags - 1) if support[i, j]]
    delta = [abs(complex(rc[i, j]) - np.vdot(chirp, raw[i, j:j + len(chirp)].astype(np.complex128))) for i, j in choices]
    largest = float(np.max(abs(rc)))
    discrepancy = float(max(delta) / largest) if delta and largest > 0 else None
    if discrepancy is not None and discrepancy >= CORRELATION_WITNESS_ERROR:
        raise ValueError("Full-pulse range compression differs from direct calculation")
    diag = {"science_shape": list(raw.shape), "fully_finite_nonzero_raw_lines": int(complete_raw_lines.sum()),
            "nonfinite_raw_samples": int((~usable_raw).sum()), "allzero_or_empty_raw_lines": int((~nonzero_line).sum()),
            "valid_rc_lag_pulse_pairs": int(np.count_nonzero(support)), "available_rc_lags_per_pulse": lags,
            "direct_chirp_witnesses_checked": len(choices), "direct_chirp_max_relative_error": discrepancy}
    return rc, support, diag


def all_windows(rc, support, fft_threads):
    starts = len(rc) - WINDOW_PULSES + 1
    lags = rc.shape[1]
    apodization = np.hanning(WINDOW_PULSES).astype(np.float32)[:, None]
    pulse = np.arange(WINDOW_PULSES)
    check_windows = {0, starts // 4, starts // 2, starts - 1}
    checked = []
    tested_range_windows, fully_valid = 0, 0
    min_range_columns = lags
    nonzero_windows = 0
    finite_power_peak = 0.
    for i in range(starts):
        slab = slice(i, i + WINDOW_PULSES)
        active = support[slab].all(axis=0)
        shifted = np.where(support[slab], rc[slab], 0.) * apodization
        spectrum = fft.fft(shifted, axis=0, norm="ortho", workers=fft_threads)
        available = active & np.isfinite(spectrum).all(axis=0)
        n = int(available.sum())
        tested_range_windows += n
        fully_valid += n == lags
        min_range_columns = min(min_range_columns, n)
        if n:
            peak = float(np.max(abs(spectrum[:, available])))
            finite_power_peak = max(finite_power_peak, peak**2)
            nonzero_windows += peak > 0
            if i in check_windows and peak > 0:
                pass_lags = np.flatnonzero(available)
                for k, j in zip((0, 21, 63), pass_lags[[0, len(pass_lags) // 2, -1]], strict=True):
                    independent = np.dot(np.exp(-2j * np.pi * k * pulse / WINDOW_PULSES), shifted[:, j]) / np.sqrt(WINDOW_PULSES)
                    checked.append(float(abs(spectrum[k, j] - independent) / peak))
        if (i + 1) % 350 == 0:
            print(f"{i+1}/{starts} local full-range 64-pulse transforms", flush=True)
    dft_error = max(checked) if checked else None
    if dft_error is not None and dft_error >= CORRELATION_WITNESS_ERROR:
        raise ValueError("Native RD result differs from direct DFT")
    return {"native_rd_shape_per_start": [WINDOW_PULSES, lags], "candidate_time_starts": starts,
            "time_starts_transformed": starts, "time_starts_with_all_range_columns_valid": fully_valid,
            "time_starts_with_finite_nonzero_power": nonzero_windows,
            "minimum_valid_range_columns_per_start": min_range_columns,
            "numerically_valid_64_pulse_range_windows": tested_range_windows, "available_64_pulse_range_windows": starts * lags,
            "direct_dft_witnesses_tested": len(checked), "direct_dft_max_relative_error": dft_error,
            "peak_finite_power": finite_power_peak}


def persist(path, receipt):
    temp = path.with_suffix(".json.part")
    temp.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(path)


def run(workers, fft_threads, output):
    data = (RANGE / "chunk_support.json").read_bytes()
    plan = json.loads(data)
    primary = plan["options"]["2000"]["3000"]
    chosen = primary["group_details"]
    if primary["compressed_bytes"] != SIGNAL_BYTES or {int(g) for g, q in chosen.items() if q["storage_columns"]} != set(GROUPS):
        raise ValueError("Established Baltic two-burst scope differs from requested acquisition")
    if any(chosen[str(g)]["storage_columns"] != list(range(8)) for g in GROUPS):
        raise ValueError("Declared geometry scheme does not contain both range dimensions in full")
    prior = json.loads((PREVIOUS / "coverage.json").read_bytes())
    groups = {q["group"]: q for q in prior["groups"] if q["group"] in GROUPS}
    meta = Reader()
    packets = {g: collect_packet_metadata(meta, groups[g]) for g in GROUPS}
    stock = {g: inventory(meta, g, plan, groups[g]) for g in GROUPS}
    total = sum(sum(q.values()) for q in stock.values())
    if total != SIGNAL_BYTES:
        raise ValueError("Publisher chunk listing differs from exactly approved signal byte budget")
    print(f"Full headers verified for groups 25 and 31, {meta.used} metadata bytes; 256 science chunks catalogued", flush=True)
    status = {"state": "metadata_preflight_completed", "groups": {}, "fixed_source_sha256": sha256(data).hexdigest(),
              "anonymous_public_metadata_bytes": meta.used, "authorized_science_compressed_bytes": total,
              "range_and_nominal_64_pulse_geometry_from_prior_km2": primary["selected_marine_km2"],
              "verified_calibrated_common_search_area_km2": None, "actual_detection_scored_area_km2": None,
              "full_pulse_array_representation": "in_memory_only", "ais_positions_read": 0, "gating": "identity_free"}
    persist(output, status)
    for g in GROUPS:
        begin = perf_counter()
        summary = packets[g][2]
        raw, objects = acquire(g, groups[g], stock[g], workers)
        summary["acquisition"] = {"planned_object_count": len(stock[g]),
                                  "received_decoded_object_count": sum(q["state"] == "read_decoded" for q in objects.values()),
                                  "science_body_bytes_received": sum(q["bytes"] for q in objects.values()),
                                  "failed_chunks": [[y, x, q["error_type"]] for (y, x), q in sorted(objects.items()) if q["state"] == "failed"]}
        status["state"] = f"group_{g}_objects_processed_for_transfer"
        status["groups"][str(g)] = summary
        persist(output, status)
        rc, support, summary["range_compression_and_validity"] = compress(raw, packets[g][0], packets[g][1])
        del raw
        summary["full64_numerical_processing"] = all_windows(rc, support, fft_threads)
        del rc, support
        summary["group_elapsed_seconds"] = perf_counter() - begin
        status["state"] = f"group_{g}_signal_complete"
        persist(output, status)
        print(f"group {g} completed numerical full-range processing", flush=True)
    groups_read = status["groups"].values()
    status["total_received_science_body_bytes"] = sum(q["acquisition"]["science_body_bytes_received"] for q in groups_read)
    status["state"] = "both_group_signal_diagnostics_complete"
    persist(output, status)
    return status


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--fft-threads", type=int, default=2)
    cli.add_argument("--output", type=Path, default=HERE / "signal_validation.json")
    args = cli.parse_args()
    run(args.workers, args.fft_threads, args.output)
