"""Use the declared waveform and storage lengths for a bounded IW2 witness."""
from datetime import datetime
import importlib.util
import json
from math import ceil
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve
import zstandard

HERE = Path(__file__).resolve().parent
READER = HERE.parent / "independent_anonymous_raw_routes" / "check_baltic_echo.py"
GROUP = 33
CAP = 1_250_000


def run():
    spec = importlib.util.spec_from_file_location("baltic_verified_reader", READER)
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    source.LIMIT = CAP
    report = json.loads((HERE / "coverage.json").read_bytes())
    group, = [g for g in report["groups"] if g["group"] == GROUP]
    first = datetime.fromisoformat(group["first_utc"])
    base = f"{source.PUBLIC}{source.PRODUCT}/burst_{GROUP}/"
    reader = source.BoundedReader()
    blob, code = reader.read(base + "zarr.json", size=source.PREFIX)
    packets = source.headers_from_prefix(blob)
    raw_start, raw_end = source.time_utc(packets[0]), source.time_utc(packets[-1])
    if raw_start != first or packets[0]["swath_number"] - 9 != int(group["swath"][-1]):
        raise ValueError("Sample packet UTC or swath differs from the independently read group")
    chunk_rows, chunk_cols = group["chunk_shape"]
    chirp_len = group["chirp_samples"]
    columns = group["shape"][1]
    required_chunks = ceil((chirp_len + 511) / chunk_cols)
    first_chunk = max(0, (columns // chunk_cols - required_chunks) // 2)
    rows, chunks = [], []
    for idx in range(first_chunk, first_chunk + required_chunks):
        data, status = reader.read(base + f"echo/c/0/{idx}")
        output = zstandard.ZstdDecompressor().decompress(data, max_output_size=8 * chunk_rows * chunk_cols)
        rows.append(np.frombuffer(output, dtype="<c8").reshape(chunk_rows, chunk_cols)[:source.COUNT])
        chunks.append({"chunk": [0, idx], "compressed_bytes": len(data), "http_status": status})
    raw = np.hstack(rows)[:, :chirp_len + 511].astype(np.complex128)
    if raw.shape != (source.COUNT, chirp_len + 511) or not np.isfinite(raw).all() or not raw.real.any() or not raw.imag.any():
        raise ValueError("Sampled aligned chunks have incomplete or empty raw-waveform support")
    tx = packets[0]
    sample = group["fast_time_hz"]
    t = np.arange(chirp_len) / sample
    reference = np.exp(2j * np.pi * (tx["tx_pulse_start_freq"] * t + .5 * tx["tx_ramp_rate"] * t**2)) / np.sqrt(chirp_len)
    rc = fftconvolve(raw, reference[::-1].conj()[None], axes=1, mode="valid")
    taper = np.hanning(source.COUNT)[:, None]
    rd = np.fft.fftshift(np.fft.fft(rc * taper, axis=0, norm="ortho"), axes=0)
    sites = [(0, 0), (source.COUNT - 1, 511), (11, 211)]
    err_rc = max(abs(rc[i, j] - np.vdot(reference, raw[i, j:j + chirp_len])) for i, j in sites) / np.max(abs(rc))
    axis = np.arange(source.COUNT)
    err_rd = max(abs(rd[i, j] - np.dot(np.exp(-2j * np.pi * (i - source.COUNT // 2) * axis / source.COUNT),
                                       rc[:, j] * taper[:, 0]) / np.sqrt(source.COUNT)) for i, j in sites) / np.max(abs(rd))
    if max(err_rc, err_rd) >= 2e-12:
        raise ValueError("Direct range or Doppler cross-check failed")
    return {"group": GROUP, "swath": group["swath"], "public_source_pulse_utc": [raw_start.isoformat(), raw_end.isoformat()],
            "catalog_slc_burst": group["slc_burst"], "actual_annot_http_status": code, "file_chunks": chunks,
            "exact_group_application_receipt_bytes": reader.total, "native_rd_shape": list(rd.shape),
            "absolute_raw_lags_covered": [first_chunk * chunk_cols, first_chunk * chunk_cols + 511],
            "range_relative_error": float(err_rc), "dft_relative_error": float(err_rd),
            "previous_iw3_group28_native_rd_verified": {"group": 28, "rd_shape": [32, 512], "transfer_bytes": 851938},
            "earlier_iw1_group29_small_probe_status": "two range chunks are narrower than the measured chirp",
            "prior_attempt_group29_transport_upper_bytes": CAP,
            "actual_measured_detection_area_km2": None, "formal_confirmation_scored": False}


if __name__ == "__main__":
    result = run()
    (HERE / "multi_swath_echo.json").write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n",
                                               encoding="utf8")
    print(json.dumps(result, allow_nan=False), flush=True)
