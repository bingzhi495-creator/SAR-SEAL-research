"""Bounded anonymous validation of a Baltic RFInject baseline echo window."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from time import sleep
from urllib.parse import urljoin, urlparse

import numpy as np
import requests
from scipy.signal import fftconvolve
import zstandard

PUBLIC = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
PRODUCT = "s1a-iw-raw-s-vv-20250724t045956-20250724t050028-060221-077bcd.zarr"
GROUP = 10
COUNT = 32
LIMIT = 1_650_000
PREFIX = 210_000
RANGE_RATIOS = {8: 3 / 7, 9: 5 / 16, 11: 4 / 11}
GPS_EPOCH = datetime(1980, 1, 6, tzinfo=timezone.utc)


def public_url(url):
    host = urlparse(url).hostname or ""
    return host == "huggingface.co" or (host.startswith("cas-bridge.") and host.endswith(".hf.co"))


class BoundedReader:
    def __init__(self):
        self.total = 0

    def read(self, url, *, size=None, max_bytes=680_000):
        headers = {"Accept-Encoding": "identity"}
        if size is not None:
            headers["Range"] = f"bytes=0-{size - 1}"
        for _ in range(4):
            if not public_url(url):
                raise ValueError("Unrecognized public redirect host")
            for attempt in range(3):
                try:
                    response = requests.get(url, headers=headers, auth=lambda r: r, allow_redirects=False,
                                            stream=True, timeout=(6, 14))
                    break
                except (requests.ConnectionError, requests.Timeout) as exc:
                    if attempt == 2:
                        raise OSError(f"Public transport failed at {urlparse(url).hostname} ({type(exc).__name__})") from None
                    sleep(.25 * (attempt + 1))
            with response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["Location"])
                    continue
                if size is not None:
                    expected = f"bytes 0-{size - 1}/"
                    if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(expected):
                        raise ValueError(f"Unverified explicit range, status {response.status_code}")
                elif response.status_code != 200:
                    raise ValueError(f"Unverified public file, status {response.status_code}")
                cap = min(size if size is not None else max_bytes, LIMIT - self.total)
                length = response.headers.get("Content-Length")
                if cap < 1 or (length is not None and int(length) > cap):
                    raise ValueError("Response would exceed the bounded retrieval")
                data = response.raw.read(cap)
                self.total += len(data)
                if (size is not None and len(data) != size) or (length is not None and len(data) != int(length)):
                    raise ValueError("Truncated exact-range or full-object transfer")
                if size is None and length is None and len(data) == cap:
                    raise ValueError("Full response has no verified ending within cap")
                return data, response.status_code
        raise ValueError("Too many public redirects")


def headers_from_prefix(blob):
    prefix = blob.decode("ascii")
    parser = json.JSONDecoder()
    starts = list(re.finditer(r'\{\s*"packet_version_number"', prefix))
    packets = [parser.raw_decode(prefix, m.start())[0] for m in starts[:COUNT]]
    if len(packets) != COUNT:
        raise ValueError("Fixed header prefix does not contain the entire short observation")
    first = packets[0]
    keys = ("swath_number", "range_decimation", "samples_per_line", "tx_pulse_start_freq",
            "tx_ramp_rate", "tx_pulse_length", "rank", "pri", "swst", "rx_channel_id")
    for i, packet in enumerate(packets):
        if (packet["pri_count"] != first["pri_count"] + i or packet["signal_type_name"] != "echo"
                or packet["error_flag"] or not packet["sync_marker_valid"]
                or any(packet[k] != first[k] for k in keys)):
            raise ValueError("Burst headers do not establish contiguous and compatible echo packets")
    return packets


def time_utc(packet):
    return GPS_EPOCH + timedelta(seconds=packet["coarse_time"] - 18, microseconds=packet["fine_time"] * 1e6)


def run():
    reader = BoundedReader()
    base = f"{PUBLIC}{PRODUCT}/burst_{GROUP}/"
    data, echo_status = reader.read(base + "echo/zarr.json", max_bytes=4096)
    echo = json.loads(data)
    if (echo["data_type"], echo["zarr_format"]) != ("complex64", 3):
        raise ValueError("Unexpected science format")
    rows, columns = echo["shape"]
    chunk_rows, chunk_cols = echo["chunk_grid"]["configuration"]["chunk_shape"]
    if rows < COUNT or chunk_rows < COUNT:
        raise ValueError("Requested pulses do not fit the bounded first-chunk support")
    blob, header_status = reader.read(base + "zarr.json", size=PREFIX)
    packets = headers_from_prefix(blob)
    if packets[0]["samples_per_line"] != columns:
        raise ValueError("Array and packet sample counts disagree")
    fs = 4 * 37.53472224e6 * RANGE_RATIOS[packets[0]["range_decimation"]]
    chirp_length = round(fs * packets[0]["tx_pulse_length"])
    first_chunk = (columns // chunk_cols) // 2 - 1
    pieces = []
    chunk_receipts = []
    for chunk in (first_chunk, first_chunk + 1):
        data, status = reader.read(base + f"echo/c/0/{chunk}")
        decoded = zstandard.ZstdDecompressor().decompress(data, max_output_size=8 * chunk_rows * chunk_cols)
        arr = np.frombuffer(decoded, dtype="<c8").reshape(chunk_rows, chunk_cols)
        pieces.append(arr[:COUNT])
        chunk_receipts.append({"chunk": [0, chunk], "http_status": status, "compressed_bytes": len(data)})
    raw = np.hstack(pieces)[:, :chirp_length + 511]
    if raw.shape[1] != chirp_length + 511 or not np.isfinite(raw).all() or not raw.real.any() or not raw.imag.any():
        raise ValueError("Incomplete or empty sample rectangle")
    t = np.arange(chirp_length, dtype=float) / fs
    tx = packets[0]
    chirp = np.exp(2j * np.pi * (tx["tx_pulse_start_freq"] * t + .5 * tx["tx_ramp_rate"] * t**2)) / np.sqrt(chirp_length)
    rc = fftconvolve(raw.astype(np.complex128), chirp[::-1].conj()[None, :], axes=1, mode="valid")
    tapered = rc * np.hanning(COUNT)[:, None]
    rd = np.fft.fftshift(np.fft.fft(tapered, axis=0, norm="ortho"), axes=0)
    sites = [(0, 0), (COUNT - 1, 511), (11, 211)]
    time_err = max(abs(rc[i, j] - np.vdot(chirp, raw[i, j:j + chirp_length])) for i, j in sites) / np.max(abs(rc))
    slow_axis = np.arange(COUNT)
    freq_err = max(abs(rd[i, j] - np.dot(np.exp(-2j * np.pi * (i - COUNT // 2) * slow_axis / COUNT),
                                       tapered[:, j]) / np.sqrt(COUNT)) for i, j in sites) / np.max(abs(rd))
    if not max(time_err, freq_err) < 2e-12:
        raise ValueError("Independent direct range and Doppler transforms disagree")
    return {"product": PRODUCT, "baseline_echo_group": GROUP, "burst_swath_number": tx["swath_number"],
            "source_pulse_utc": [time_utc(packets[0]).isoformat(), time_utc(packets[-1]).isoformat()],
            "headers": {"http_status": header_status, "bytes_received": len(blob), "uniform_pri_seconds": tx["pri"]},
            "echo_metadata": {"http_status": echo_status, "shape": echo["shape"], "chunk_shape": [chunk_rows, chunk_cols]},
            "echo_chunks": chunk_receipts, "total_science_transport_bytes": reader.total,
            "pulse_compression": {"chirp_length_samples": chirp_length, "range_sample_hz": fs, "samples_before_pulse_compression": list(raw.shape)},
            "native_rd_shape": list(rd.shape), "native_rd_doppler_spacing_hz": 1 / (COUNT * tx["pri"]),
            "direct_check": {"range_relative_error": float(time_err), "dft_relative_error": float(freq_err)},
            "effective_search_area_verified": False, "ais_positions_read": 0, "formal_confirmation_scored": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "poland_echo.json")
    args = parser.parse_args()
    result = run()
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, allow_nan=False))
