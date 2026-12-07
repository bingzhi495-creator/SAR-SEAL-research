"""Bounded read of both predeclared Iffezheim nominal chamber range envelopes."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.signal import fftconvolve
import zstandard


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "iffezheim_rhine_closed_reach_native"
GEOMETRY = HERE.parent / "iffezheim_lock_geolocation"
PROTOCOL_KEY = "1196035514db2265893e86ddca8369ca207498ef887a9bb1be72afceadc01e0e"
TERMS = runpy.run_path(str(PARENT / "repro.py"))["BASE"].__globals__
ALGORITHMS = TERMS["BoundedReader"]
WIDTH = 512
SHIFT = 96
LIMIT = 2_700_000


class LimitedReader(ALGORITHMS):
    """Reuse the anonymous access caller with an independent per-mother budget."""

    def read(self, url, *, size=None, max_bytes=770_000):
        from types import FunctionType
        impl = ALGORITHMS.read
        source = impl.__globals__ | {"LIMIT": LIMIT}
        return FunctionType(impl.__code__, source)(self, url, size=size, max_bytes=max_bytes)


def digest(body):
    return sha256(body).hexdigest()


def read_verified_meta(request, reader, size=None):
    payload, status = reader.read(request["source"], size=size, max_bytes=4096)
    if digest(payload) != request["sha256"] or status != request["http"]:
        raise ValueError("Earlier metadata fingerprint has changed")
    return payload


def range_plan(estimates, n_columns, chirp, range_chunk):
    bounds = [v["nominal_chamber_columns"] for v in estimates.values()]
    limits = min(x[0] for x in bounds), max(x[1] for x in bounds)
    left = round(sum(limits)/2) - WIDTH//2
    right = left + WIDTH + chirp - 1
    if not 0 <= left < right <= n_columns:
        raise ValueError("The complete chamber range convolution is outside the measured array")
    absolute = np.arange(left, left + WIDTH)
    membership = {g: (absolute >= np.floor(a[0])) & (absolute <= np.ceil(a[1]))
                  for g, a in zip(estimates, bounds, strict=True)}
    if (not all(v.any() for v in membership.values())
            or np.floor(limits[0]) - SHIFT < left or np.ceil(limits[1]) + SHIFT >= left + WIDTH):
        raise ValueError("Disjoint control or chamber range support is missing")
    chunks = list(range(left//range_chunk, (right-1)//range_chunk+1))
    return left, right, chunks, membership


def capture(prior, geom):
    reader = LimitedReader()
    header = read_verified_meta(prior["header"], reader, size=210_000)
    packets = TERMS["headers_from_prefix"](header)
    first = packets[0]
    data = json.loads(read_verified_meta(prior["array_metadata"], reader))
    if (data["zarr_format"], data["data_type"], data["codecs"][-1]["name"]) != (3, "complex64", "zstd"):
        raise ValueError("Public array encoding changed")
    pulse_chunk, range_chunk = data["chunk_grid"]["configuration"]["chunk_shape"]
    n_rows, n_columns = data["shape"]
    if (len(packets) != 32 or len(packets) > min(pulse_chunk,n_rows)
            or n_columns != first["samples_per_line"] or range_chunk != geom["range_chunk_width"]):
        raise ValueError("Incompatible public packet and array geometry")
    fs = 4*37.53472224e6*TERMS["RATIOS"][first["range_decimation"]]
    length = round(fs*first["tx_pulse_length"])
    if fs != prior["range_sample_rate_hz"] or length != prior["chirp_samples"]:
        raise ValueError("Inherited range scale has changed")
    start, stop, chunks, membership = range_plan(geom["estimates"], n_columns, length, range_chunk)
    prefix = prior["array_metadata"]["source"].removesuffix("zarr.json")
    radar, transport = [], []
    for chunk in chunks:
        url = prefix + f"c/0/{chunk}"
        raw, status = reader.read(url)
        re = zstandard.ZstdDecompressor().decompress(raw, max_output_size=8*pulse_chunk*range_chunk)
        if len(re) != 8*pulse_chunk*range_chunk:
            raise ValueError("Unexpected uncompressed block grid")
        arr = np.frombuffer(re, dtype="<c8").reshape(pulse_chunk, range_chunk)
        radar.append(arr[:len(packets)])
        transport.append({"source": url, "status": status, "bytes": len(raw), "sha256": digest(raw)})
    first_read = chunks[0]*range_chunk
    selection = np.hstack(radar)[:,start-first_read:stop-first_read].astype(np.complex128)
    if (selection.shape != (32,WIDTH+length-1) or not np.isfinite(selection).all()
            or not (selection != 0).any(axis=0).all() or not (selection != 0).any(axis=1).all()):
        raise ValueError("Incomplete real echo input")
    t = np.arange(length)/fs
    chirp = np.exp(2j*np.pi*(first["tx_pulse_start_freq"]*t+.5*first["tx_ramp_rate"]*t**2))/np.sqrt(length)
    rc = fftconvolve(selection, chirp[::-1].conj()[None,:], axes=1, mode="valid")
    tapered = rc*np.hanning(32)[:,None]
    rd = np.fft.fftshift(np.fft.fft(tapered, axis=0, norm="ortho"), axes=0)
    if not np.isfinite(rd).all() or rc.shape != (32, WIDTH) or not (rc != 0).any(axis=0).all():
        raise ValueError("Incomplete true range compression")
    pairs = ((0,0),(11,211),(31,511))
    e_rc = max(abs(rc[i,j]-np.vdot(chirp,selection[i,j:j+length])) for i,j in pairs)/abs(rc).max()
    e_rd = max(abs(rd[i,j]-np.dot(np.exp(-2j*np.pi*(i-16)*np.arange(32)/32),tapered[:,j])/np.sqrt(32))
               for i,j in pairs)/abs(rd).max()
    if max(e_rc,e_rd) >= 2e-12:
        raise ValueError("Independent direct methods differ")
    pri = first["pri"]
    utc = [TERMS["time_utc"](p).isoformat() for p in (packets[0],packets[-1])]
    if utc != prior["first_last_packet_utc"]:
        raise ValueError("A different aperture was observed")
    return summarize(rd, pri, membership, geom["estimates"]) | {
        "echo": transport, "packet_utc": utc, "read_total_bytes": reader.total,
        "new_distance_output": [start, start+WIDTH-1], "raw_support": [start,stop-1],
        "new_rd_shape": list(rd.shape), "old_distance_output": geom["old_distance_columns"],
        "range_sample_rate_hz": fs, "range_sample_spacing_m": geom["spacing_m"],
        "pri_seconds": pri, "chirp_samples": length, "range_chunk_width": range_chunk,
        "real_input_nonzero": int(np.count_nonzero(selection)),
        "range_direct_relative_error": float(e_rc), "doppler_direct_relative_error": float(e_rd)}


def circular_frequency_indices(lo, hi, offset, prf):
    axis = (np.arange(32)-16)*prf/32
    center = (lo+hi)/2 + offset*prf/32
    delta = (axis-center+prf/2)%prf-prf/2
    return np.flatnonzero(np.abs(delta) <= (hi-lo)/2+prf/64)


def measure(power, fc, ranges):
    if not len(fc):
        raise ValueError("No measured Doppler bin lies inside the fixed support")
    cells = np.flatnonzero(ranges)
    if cells[0]-SHIFT < 0 or cells[-1]+SHIFT >= power.shape[1]:
        raise ValueError("Fixed local range control is outside the range envelope")
    region = power[np.ix_(fc,cells)]
    low = power[np.ix_(fc,cells-SHIFT)]
    high = power[np.ix_(fc,cells+SHIFT)]
    peak = np.quantile(region,.95)
    near, far = np.median(low),np.median(high)
    ref = np.median(np.c_[low,high])
    if min(peak,near,far,ref) <= 0:
        raise ValueError("Cannot compute a local power contrast")
    return {"fft_centered_bin_offsets": (fc-16).tolist(), "range_columns": len(cells), "cells": int(region.size),
            "contrast_db_both_flanks": float(10*np.log10(peak/ref)),
            "contrast_db_nearer_flank": float(10*np.log10(peak/near)),
            "contrast_db_farther_flank": float(10*np.log10(peak/far))}


def summarize(rd, pri, occupied, estimates):
    masks = occupied | {"union": np.logical_or.reduce(list(occupied.values()))}
    frequencies = {k: v["stationary_doppler_hz"] for k,v in estimates.items()}
    frequencies["union"] = (min(k[0] for k in frequencies.values()),max(k[1] for k in frequencies.values()))
    result = {}
    for name, good in masks.items():
        bounds = frequencies[name]
        result[name] = {tag: measure(abs(rd)**2,circular_frequency_indices(*bounds,g,1/pri),good)
                        for tag,g in (("nominal",0),("quarter_prf",8),("half_prf",16))}
    return {"measurements": result, "shared_range_columns": int(np.logical_and.reduce(list(occupied.values())).sum()),
            "doppler_bin_hz": 1/(32*pri)}


def run():
    if digest((HERE/"PROTOCOL_ZH.md").read_bytes()) != PROTOCOL_KEY:
        raise ValueError("Fixed reading protocol changed")
    priors = json.loads((PARENT/"native_echo.json").read_bytes())
    geometry = json.loads((GEOMETRY/"geometry.json").read_bytes())["radar"]
    with ThreadPoolExecutor(2) as pool:
        jobs = {key: pool.submit(capture,val,geometry[key]) for key,val in priors.items()}
        result = {}
        for k, task in jobs.items():
            try:
                result[k] = {"status": "complete"} | task.result()
            except (ValueError, OSError) as error:
                result[k] = {"status": "unavailable", "reason": str(error)}
    return {"protocol_sha256": PROTOCOL_KEY,"radar": result,"formal_scored_water_km2": 0,
            "same_time_vessel_truth": 0, "raw_files_written": 0,"training_updates": 0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = run()
    args.output.write_text(json.dumps(payload,indent=2,sort_keys=True,allow_nan=False)+"\n",
                           encoding="utf8",newline="\n")
    print(json.dumps({k:v["status"] for k,v in payload["radar"].items()}), flush=True)
