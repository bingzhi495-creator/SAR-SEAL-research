"""Decode only two predeclared geometry-selected anonymous VV sample windows."""

import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy.signal import fftconvolve
import zstandard

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "independent_anonymous_raw_routes"))
import check_baltic_echo as public

CAP = 3 * 1024**2
META_CAP = 4096
GROUPS = (25, 31)


def measure(reader, group, plan, result):
    group_id = group["group"]
    base = f"{public.PUBLIC}{public.PRODUCT}/burst_{group_id}/"
    raw_rows, raw_width = group["chunk_shape"]
    count, lags = plan["pulse_count"], plan["lag_count"]
    if count != public.COUNT or not 0 < count <= raw_rows or plan["slow_time_row"] != 0:
        raise ValueError("Unexpected predeclared pulse support")

    body, code = reader.read(base + "echo/zarr.json", max_bytes=META_CAP)
    result["echo_metadata"] = {"http_status": code, "bytes": len(body)}
    meta = json.loads(body)
    if (meta["zarr_format"] != 3 or meta["data_type"] != "complex64" or meta["shape"] != group["shape"]
            or meta["chunk_grid"]["configuration"]["chunk_shape"] != group["chunk_shape"]):
        raise ValueError("Measured storage format disagrees with public coverage")
    headers, code = reader.read(base + "zarr.json", size=public.PREFIX)
    result["pulse_metadata"] = {"http_status": code, "bytes": len(headers)}
    pulses = public.headers_from_prefix(headers)
    tx = pulses[0]
    first, last = public.time_utc(tx), public.time_utc(pulses[-1])
    fs = 4 * 37.53472224e6 * public.RANGE_RATIOS[tx["range_decimation"]]
    chirp = round(fs * tx["tx_pulse_length"])
    if (first.isoformat() != group["first_utc"] or tx["pri_count"] != group["first_pri_count"]
            or np.ceil(fs) != np.ceil(group["fast_time_hz"]) or chirp != group["chirp_samples"]
            or tx["swath_number"] - 9 != int(group["swath"][-1]) or tx["samples_per_line"] != group["shape"][1]):
        raise ValueError("Measured headers disagree with the planned group")
    result["pulse_utc"] = [first.isoformat(), last.isoformat()]

    raw_start, raw_end = plan["expected_raw_interval"]
    result["planned_range_lags"] = plan["expected_whole_window_lags"]
    result["planned_raw_samples"] = plan["expected_raw_interval"]
    objects = {int(x): amount for x, amount in plan["compressed_chunk_bytes_by_column"].items()}
    if set(objects) != set(range(raw_start // raw_width, raw_end // raw_width + 1)):
        raise ValueError("Declared raw window does not exactly match planned chunk boundaries")
    parts = []
    result["range_chunk_receipts"] = []
    for col, expected in sorted(objects.items()):
        packed, code = reader.read(base + f"echo/c/0/{col}", max_bytes=expected)
        result["range_chunk_receipts"].append({"slow_time_row": 0, "fast_time_column": col,
                                               "http_status": code, "compressed_bytes": len(packed)})
        if len(packed) != expected:
            raise ValueError("Received range object differs in size from its own public inventory")
        unpacked = zstandard.ZstdDecompressor().decompress(packed, max_output_size=8 * raw_rows * raw_width)
        parts.append(np.frombuffer(unpacked, dtype="<c8").reshape(raw_rows, raw_width)[:count])
    offset = raw_start - min(objects) * raw_width
    raw = np.concatenate(parts, axis=1)[:, offset:offset + chirp + lags - 1].astype(np.complex128)
    if raw.shape != (count, chirp + lags - 1) or not np.isfinite(raw).all() or not raw.real.any() or not raw.imag.any():
        raise ValueError("Decoded complex waveform does not fill a finite, nonempty planned sample rectangle")

    t = np.arange(chirp) / fs
    reference = np.exp(2j * np.pi * (tx["tx_pulse_start_freq"] * t + .5 * tx["tx_ramp_rate"] * t**2)) / np.sqrt(chirp)
    rc = fftconvolve(raw, reference[::-1].conj()[None, :], axes=1, mode="valid")
    window = rc * np.hanning(count)[:, None]
    rd = np.fft.fftshift(np.fft.fft(window, axis=0, norm="ortho"), axes=0)
    i, j = zip((0, 0), (count - 1, lags - 1), (count // 3, lags // 2), strict=True)
    direct_rc = [np.vdot(reference, raw[p, r:r + chirp]) for p, r in zip(i, j, strict=True)]
    omega = np.exp(-2j * np.pi * (np.asarray(i)[:, None] - count // 2) * np.arange(count) / count)
    direct_rd = np.sum(omega * window[:, j].T, axis=1) / np.sqrt(count)
    erc = float(max(abs(rc[i, j] - direct_rc)) / np.max(abs(rc)))
    erd = float(max(abs(rd[i, j] - direct_rd)) / np.max(abs(rd)))
    if not max(erc, erd) < 2e-12:
        raise ValueError("Native RD did not reproduce direct correlation and DFT checks")
    result.update(native_rd_shape=list(rd.shape), domain="range-compressed slant range by azimuth Doppler",
                  range_relative_error=erc, dft_relative_error=erd, state="verified_native_window")


def run():
    geometry_data = (HERE / "chunk_support.json").read_bytes()
    geometry = json.loads(geometry_data)
    source = json.loads((HERE.parent / "baltic_rf_free_coverage" / "coverage.json").read_bytes())
    groups = {x["group"]: x for x in source["groups"]}
    plan = geometry["independent_waveform_witness_plan"]
    primary = geometry["options"]["2000"]["3000"]
    if primary["selected_marine_km2"] < 3000 or set(plan) != {str(g) for g in GROUPS}:
        raise ValueError("Primary no-label geo-aware acquisition plan is unavailable")
    reserved = sum(public.PREFIX + META_CAP + sum(x["compressed_chunk_bytes_by_column"].values()) for x in plan.values())
    if reserved > CAP:
        raise ValueError("Predeclared exact object sizes plus metadata exceed the entire probe budget")
    public.LIMIT = CAP
    reader = public.BoundedReader()
    receipts = []
    for g in GROUPS:
        before = reader.total
        result = {"group": g, "polarization": "VV", "slc_burst": groups[g]["slc_burst"], "state": "started"}
        try:
            measure(reader, groups[g], plan[str(g)], result)
        except (OSError, ValueError, zstandard.ZstdError) as error:
            result.update(state="failed_bounded_probe", error_type=type(error).__name__, detail=str(error))
        result["application_body_bytes"] = reader.total - before
        receipts.append(result)
        print(result, flush=True)
    return {"byte_cap": CAP, "predeclared_body_upper_bound_bytes": reserved, "application_body_bytes": reader.total,
            "geometry_plan_sha256": sha256(geometry_data).hexdigest(), "receipts": receipts,
            "actual_measured_detection_area_km2": None, "ais_positions_read": 0, "formal_confirmation_scored": False}


if __name__ == "__main__":
    witness = run()
    (HERE / "geographic_echo_checks.json").write_text(json.dumps(witness, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                                     encoding="utf8")
