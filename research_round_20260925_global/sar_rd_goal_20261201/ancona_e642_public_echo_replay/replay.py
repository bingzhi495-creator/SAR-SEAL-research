"""Replay the original E642 public echo window without any location inputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sys
import time

import numpy as np
from scipy.signal import fftconvolve
import zstandard

HERE = Path(__file__).resolve().parent
CONTINUATION = HERE.parent
sys.path.insert(0, str(CONTINUATION / "celtic_82c1_georeferenced_rd"))
import public_inputs as wire


HF = "https://huggingface.co"
BUCKET = "ESA-philab/RFInject-v1-L0"
PRODUCT = "s1a-iw-raw-s-vh-20221006t051943-20221006t052016-045317-056af5.zarr"
BURST = f"{PRODUCT}/burst_25/"
RESOLVE = f"{HF}/buckets/{BUCKET}/resolve/{BURST}"
TREE = f"{HF}/api/buckets/{BUCKET}/tree/{BURST}"
PREVIOUS = CONTINUATION / "ancona_e642_native_tight_window"
HEADER_CAP = 3_800_000
LISTING_CAP = 32 * 1024
CHUNK_CAP = 720_000
PULSES = 64
LIGHT_SPEED = 299_792_458.0


def receipt(path):
    return sha256(path.read_bytes()).hexdigest()


def write(output, name, value):
    path = output / name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def list_lane(row):
    body, _ = wire.read(TREE + f"echo/c/{row}?recursive=false&limit=100", LISTING_CAP)
    listing = json.loads(body)
    sizes = {int(obj["path"].rsplit("/", 1)[-1]): obj["size"] for obj in listing
             if obj["type"] == "file"}
    return sizes, len(body)


def locate_objects(rows, cols, chunk_rows, chunk_cols, wanted):
    lane_count, column_count = ceil(rows / chunk_rows), ceil(cols / chunk_cols)
    with ThreadPoolExecutor(max_workers=4) as pool:
        listings = list(pool.map(list_lane, range(lane_count)))
    expected_indices = set(range(column_count))
    require(all(set(lane) == expected_indices for lane, _ in listings),
            "Public lane listings are incomplete")
    matches = []
    for row in range(lane_count - 1):
        for column in range(column_count - 2):
            cells = [(i, j) for i in range(row, row + 2) for j in range(column, column + 3)]
            if [listings[i][0][j] for i, j in cells] == wanted:
                matches.append(cells)
    require(len(matches) == 1, "The original ordered size pattern does not identify one block")
    return matches[0], dict(source_directory_count=lane_count,
                            directory_bytes=sum(byte_count for _, byte_count in listings),
                            size_pattern_matches=len(matches))


def locate_pulses(packets, positions, chunk_rows, original):
    first = packets[0]
    fields = ("swst", "pri", "rank", "samples_per_line", "range_decimation", "tx_pulse_length",
              "tx_pulse_start_freq", "tx_ramp_rate", "swath_number")
    require((first["swath_number"], first["range_decimation"]) == (10, 8),
            "Unexpected packet swath or range decimation")
    for index, packet in enumerate(packets):
        require(packet["sync_marker_valid"] and not packet["error_flag"]
                and packet["signal_type_name"] == "echo"
                and packet["pri_count"] == first["pri_count"] + index
                and all(packet[key] == first[key] for key in fields),
                "Invalid packet sequence or inconsistent instrument setting")

    gps = datetime(1980, 1, 6, tzinfo=timezone.utc).timestamp()
    reference = datetime(2022, 10, 6, 5, 19, 43, tzinfo=timezone.utc).timestamp()
    clocks = np.array([packet["coarse_time"] + gps - 18 - reference + packet["fine_time"]
                       for packet in packets])
    require(np.max(abs(np.diff(clocks) - first["pri"])) <= 1 / 65536,
            "Packet cadence differs from the declared pulse interval")
    require(abs(1 / (first["pri"] * PULSES) - original["doppler_spacing_hz"]) < 1e-10,
            "Doppler spacing differs from original receipt")

    boundary = positions[-1][0] * chunk_rows
    candidates = []
    for start in range(max(0, boundary - PULSES + 1), min(boundary, len(packets) - PULSES + 1)):
        window = clocks[start:start + PULSES]
        span = window[-1] - window[0]
        relative_second = window.mean() - original["measurement_midpoint_gap_s"]
        phase_error = abs(relative_second - round(relative_second))
        if abs(span - original["selected_span_s"]) <= 2e-10 and phase_error <= 1e-6:
            candidates.append((start, span, phase_error))
    require(len(candidates) == 1, "Packet span and relative integer-second phase are not unique")
    start, span, phase_error = candidates[0]
    return start, dict(pulse_window_matches=len(candidates), pulse_count=PULSES,
                       selected_span_s=span, relative_integer_second_error_s=phase_error)


def read_echo(position, expected_size, shape):
    row, col = position
    try:
        data, _ = wire.read(RESOLVE + f"echo/c/{row}/{col}", CHUNK_CAP, class_="echo")
    except (ValueError, RuntimeError):
        raise RuntimeError("Bounded public echo object read failed") from None
    require(len(data) == expected_size, "Echo object byte count differs from lock")
    decoded = zstandard.ZstdDecompressor().decompress(
        data, max_output_size=shape[0] * shape[1] * 8)
    return data, np.frombuffer(decoded, "<c8").reshape(shape)


def process(positions, expected_sizes, shape, start, packet, step):
    with ThreadPoolExecutor(max_workers=5) as pool:
        blocks = list(pool.map(lambda item: read_echo(*item, shape),
                               zip(positions, expected_sizes, strict=True)))
    compressed = [raw for raw, _ in blocks]
    require(sum(map(len, compressed)) <= len(positions) * CHUNK_CAP,
            "Echo bytes exceeded locked aggregate cap")
    decoded = [array for _, array in blocks]
    merged = np.vstack([np.hstack(decoded[:3]), np.hstack(decoded[3:])])
    row_in_block = start - positions[0][0] * shape[0]
    iq = merged[row_in_block:row_in_block + PULSES].astype(np.complex128)

    sample_rate = LIGHT_SPEED / (2 * step)
    require(abs(sample_rate - 4 * 37.53472224e6 * 3 / 7) < 1e-5,
            "Sampling rate disagrees with packet decimation")
    chirp_size = round(packet["tx_pulse_length"] * sample_rate)
    t = np.arange(chirp_size) / sample_rate
    chirp = np.exp(2j * np.pi * (packet["tx_pulse_start_freq"] * t
                                + .5 * packet["tx_ramp_rate"] * t * t)) / np.sqrt(chirp_size)
    rc = fftconvolve(iq, chirp[None, ::-1].conj(), axes=1, mode="valid")
    weighted = rc * np.hanning(PULSES)[:, None]
    rd = np.fft.fft(weighted, axis=0, norm="ortho")
    check_positions = [(0, 0), (25, rc.shape[1] // 2), (PULSES - 1, rc.shape[1] - 1)]
    er = max(abs(np.vdot(chirp, iq[row, col:col + chirp_size]) - rc[row, col])
             for row, col in check_positions) / np.max(abs(rc))
    energy = np.sum(abs(weighted) ** 2)
    parseval = abs(np.sum(abs(rd) ** 2) - energy) / energy
    require(np.isfinite(rd).all() and np.isfinite([er, parseval]).all()
            and max(er, parseval) < 1e-10, "Range filter or RD numerical QA failed")
    return dict(iq_shape=list(iq.shape), rc_shape=list(rc.shape), rd_shape=list(rd.shape),
                rd_nonzero=int(np.count_nonzero(rd)), chirp_samples=chirp_size,
                native_matched_filter_relative_error=float(er), parseval_relative_error=float(parseval),
                compressed_wire_bytes=sum(map(len, compressed)),
                source_echo_bytes=list(map(len, compressed)),
                joined_compressed_objects_sha256=sha256(b"".join(compressed)).hexdigest())


def run(output, check):
    started = time.monotonic()
    previous_lock = PREVIOUS / "paired_lock.json"
    previous_result = PREVIOUS / "paired_results.json"
    original = json.loads(previous_lock.read_bytes())["geometry"]
    previous = json.loads(previous_result.read_bytes())
    require(previous["lock_sha256"] == receipt(previous_lock), "Previous receipt chains differ")
    signal = previous["signal"]
    expected_sizes = signal["source_echo_bytes"]
    require(len(expected_sizes) == 6, "Original receipt does not have six compressed echo objects")

    with ThreadPoolExecutor(max_workers=3) as pool:
        shape_future = pool.submit(wire.read, RESOLVE + "echo/zarr.json", 4096)
        header_future = pool.submit(wire.read, RESOLVE + f"zarr.json?ancona_native_header_prefix={HEADER_CAP}",
                                    HEADER_CAP, prefix=HEADER_CAP)
        meta, _ = shape_future.result()
        header, proof = header_future.result()
    array = json.loads(meta)
    rows, cols = array["shape"]
    chunk_rows, chunk_cols = array["chunk_grid"]["configuration"]["chunk_shape"]
    require((array["data_type"], rows, cols, chunk_rows, chunk_cols)
            == ("complex64", *original["native_shape"], *original["chunk_shape"]),
            "Public echo metadata differ from original receipt")
    require(proof["sha256"] == original["packet_header_sha256"], "Public packet header SHA-256 differs")

    objects, directory_summary = locate_objects(rows, cols, chunk_rows, chunk_cols, expected_sizes)
    packets = wire.packets(header, rows)
    start, pulse_summary = locate_pulses(packets, objects, chunk_rows, original)
    lock = dict(protocol_sha256=receipt(HERE / "PROTOCOL_ZH.md"),
                original_lock_sha256=receipt(previous_lock),
                original_result_sha256=receipt(previous_result),
                metadata_response_bytes=len(meta),
                packet_header_sha256=proof["sha256"], packet_header_bytes=len(header),
                max_native_echo_bytes=len(objects) * CHUNK_CAP, echo_object_count=len(objects),
                **directory_summary, **pulse_summary)
    lock_name = "lock.json"
    if check:
        require(json.loads((output / lock_name).read_bytes()) == lock,
                "Second pre-echo lock does not match")
    else:
        write(output, lock_name, lock)

    result = process(objects, expected_sizes, (chunk_rows, chunk_cols), start, packets[0],
                     original["sample_period_m"])
    for key in ("iq_shape", "rd_shape", "rd_nonzero", "compressed_wire_bytes", "source_echo_bytes"):
        require(result[key] == signal[key], f"Replay differs from previous aggregate for {key}")
    require(abs(result["native_matched_filter_relative_error"] - signal["matched_filter_check"]) < 5e-15
            and abs(result["parseval_relative_error"] - signal["parseval_check"]) < 5e-15,
            "FFT residuals differ from the declared original-aggregate tolerance")
    result.update(lock_sha256=receipt(output / lock_name), original_structural_aggregates_reproduced=True,
                  original_echo_hash_available=False, located_ais_report_revalidated=False,
                  paired_contrasts_revalidated=False, formal_confirmation_scored=False,
                  independently_scored_ship_count=0, independently_verified_water_area_km2=0)
    result_name = "result.json"
    if check:
        require(json.loads((output / result_name).read_bytes()) == result,
                "Independent public reads did not reproduce identical aggregates and echo hash")
        write(output, "verification.json", dict(second_live_read=True, aggregate_json_identical=True,
                    joined_compressed_objects_sha256_identical=True,
                    lock_sha256=receipt(output / lock_name), result_sha256=receipt(output / result_name),
                    replay_seconds=round(time.monotonic() - started, 3)))
    else:
        write(output, result_name, result)
    print(json.dumps(dict(check=check, duration_s=round(time.monotonic() - started, 3), **result)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    run(HERE, args.check)
