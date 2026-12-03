"""Read anonymous baseline VH raw support using the two preselected ASF IW3 times."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.signal import fftconvolve
import zstandard

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "independent_anonymous_raw_routes"))
from check_baltic_echo import BoundedReader, PUBLIC, headers_from_prefix, time_utc

PRODUCT = "s1c-iw-raw-s-vh-20250505t180145-20250505t180218-002199-004ab4.zarr"
TIMES = (("G3522283249-ASF", "2025-05-05T18:01:50.352+00:00"),
         ("G3522283156-ASF", "2025-05-05T18:01:53.110+00:00"))
PROBE_GROUPS = tuple(range(3, 11))
RANGE_RATIOS = {8: 3 / 7, 9: 5 / 16, 11: 4 / 11}


def prefix(group):
    root = f"{PUBLIC}{PRODUCT}/burst_{group}/"
    reader = BoundedReader()
    raw, status = reader.read(root + "zarr.json", size=8192)
    text = raw.decode("ascii")
    match = re.search(r'\{\s*"packet_version_number"', text)
    packet, _ = json.JSONDecoder().raw_decode(text, match.start())
    assert packet["signal_type_name"] == "echo" and packet["sync_marker_valid"] and not packet["error_flag"]
    return dict(group=group, bytes=reader.total, status=status, sha256=sha256(raw).hexdigest(),
                first_utc=time_utc(packet).isoformat(),
                swath=packet["swath_number"], signal=packet["signal_type_name"])


def select(probes):
    output = []
    for concept, when in TIMES:
        target = datetime.fromisoformat(when)
        choices = [(abs((datetime.fromisoformat(r["first_utc"]) - target).total_seconds()), r)
                   for r in probes if "first_utc" in r and r["swath"] == 12]
        if choices:
            distance, candidate = min(choices, key=lambda item: item[0])
            if distance <= .003:
                output.append((concept, candidate["group"], distance))
    return output


def calculate(group):
    root = f"{PUBLIC}{PRODUCT}/burst_{group}/"
    reader = BoundedReader()
    chunk_meta, _ = reader.read(root + "echo/zarr.json", max_bytes=4096)
    data = json.loads(chunk_meta)
    assert data["zarr_format"] == 3 and data["data_type"] == "complex64"
    rows, columns = data["shape"]
    pulse_chunk, range_chunk = data["chunk_grid"]["configuration"]["chunk_shape"]
    raw, status = reader.read(root + "zarr.json", size=210000)
    packets = headers_from_prefix(raw)
    count = len(packets)
    p = packets[0]
    assert p["swath_number"] == 12 and p["samples_per_line"] == columns
    assert count <= min(rows, pulse_chunk)
    sampling = 4 * 37.53472224e6 * RANGE_RATIOS[p["range_decimation"]]
    chirp_n = round(sampling * p["tx_pulse_length"])
    out_len = 512
    first = max(0, (columns // range_chunk) // 2 - 1)
    n_chunks = (chirp_n + out_len - 2) // range_chunk + 1
    assert n_chunks <= 2 and first + n_chunks <= (columns + range_chunk - 1) // range_chunk
    pieces = []
    transfers = []
    for col in range(first, first + n_chunks):
        path = root + f"echo/c/0/{col}"
        try:
            compressed, read_status = reader.read(path + "?download=true")
        except OSError:
            compressed, read_status = reader.read(path)
        block = zstandard.ZstdDecompressor().decompress(compressed, max_output_size=8 * pulse_chunk * range_chunk)
        pieces.append(np.frombuffer(block, dtype="<c8").reshape(pulse_chunk, range_chunk)[:count])
        transfers.append(dict(chunk=[0, col], http_status=read_status, compressed_bytes=len(compressed)))
    samples = np.hstack(pieces)[:, :chirp_n + out_len - 1].astype(np.complex128)
    assert np.isfinite(samples).all() and samples.real.any() and samples.imag.any()
    t = np.arange(chirp_n) / sampling
    chirp = np.exp(2j * np.pi * (p["tx_pulse_start_freq"] * t + .5 * p["tx_ramp_rate"] * t**2)) / np.sqrt(chirp_n)
    compressed = fftconvolve(samples, chirp[::-1].conj()[None, :], axes=1, mode="valid")
    tapered = compressed * np.hanning(count)[:, None]
    rd = np.fft.fftshift(np.fft.fft(tapered, axis=0, norm="ortho"), axes=0)
    sites = [(0, 0), (count - 1, out_len - 1), (11, 211)]
    rc_scale = np.max(np.abs(compressed))
    rd_scale = np.max(np.abs(rd))
    assert rc_scale > 0 and rd_scale > 0
    r = max(abs(compressed[i, j] - np.vdot(chirp, samples[i, j:j + chirp_n])) for i, j in sites)
    d = max(abs(rd[i, j] - np.dot(np.exp(-2j * np.pi * (i - count // 2) * np.arange(count) / count),
                                 tapered[:, j]) / np.sqrt(count)) for i, j in sites)
    assert max(r / rc_scale, d / rd_scale) < 2e-12
    return dict(group=group, first_last_utc=[time_utc(packets[i]).isoformat() for i in (0, -1)],
                swath="IW3", contiguous_pulses=count, pulse_prefix_http_status=status,
                compiled_complex_shape=list(rd.shape), doppler_bin_Hz=1 / (count * p["pri"]),
                range_correlation_relative_error=float(r / rc_scale), dft_relative_error=float(d / rd_scale),
                signal_bytes_with_metadata=reader.total, echo_chunks=transfers,
                range_span_role="Diagnostic center-band window with no geographic mapping")


def try_prefix(group):
    try:
        return prefix(group)
    except (OSError, ValueError, AssertionError) as failure:
        return dict(group=group, error=type(failure).__name__)


def run():
    with ThreadPoolExecutor(5) as pool:
        probes = list(pool.map(try_prefix, PROBE_GROUPS))
    result = dict(publisher="ESA Phi-lab RFInject baseline echo", product=PRODUCT,
                  official_matching_utc=TIMES, pulse_probes=probes, decoded=[],
                  native_samples_saved=0, detector_scoring=False)
    selected = select(probes)
    print("headers", probes, flush=True)
    result["matched_header_groups"] = [dict(asf_granule=c, group=g, discrepancy_s=d) for c, g, d in selected]
    result["failed_science_attempts"] = []
    for concept, group, clock_discrepancy_s in selected:
        try:
            receipt = calculate(group)
        except (OSError, ValueError, AssertionError) as failure:
            result["failed_science_attempts"].append(dict(group=group, error=type(failure).__name__))
            continue
        result["decoded"].append(dict(asf_granule=concept, discrepancy_s=clock_discrepancy_s, **receipt))
        print("decoded", result["decoded"], flush=True)
        break
    with (HERE / "echo_receipt.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def replay_secondary():
    earlier = json.loads((HERE / "echo_receipt.json").read_text(encoding="utf-8"))
    required = "G3522283156-ASF"
    match, = [item for item in earlier["matched_header_groups"] if item["asf_granule"] == required]
    decoded = calculate(match["group"])
    result = dict(source_product=PRODUCT, asf_granule=required,
                  timing_discrepancy_s=match["discrepancy_s"], **decoded)
    with (HERE / "echo_whole_nominal_port.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--secondary", action="store_true", help="Read the second time-matched IW3 echo")
    args = parser.parse_args()
    if args.secondary:
        replay_secondary()
    else:
        run()

