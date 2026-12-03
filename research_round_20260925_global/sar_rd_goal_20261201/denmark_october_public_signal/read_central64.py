"""Retrieve the exact public central clean echo, verify, and form native RD."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np
import zstandard

from signal_math import C_M_S, chirp, doppler, matched, verify

HERE = Path(__file__).resolve().parent
GEOMETRY = HERE.parent / "denmark_public_burst_geometry"
sys.path.insert(0, str(GEOMETRY))
from echo_inventory import API
from rfinject_timing import ASSETS, BASE, GPS_EPOCH, GPS_MINUS_UTC_2024, HEAD, get, packet_windows, utc

DATE = "20241026"
GROUP = 10
START = 673
STOP = 737
FIXED_KEYS = ("swath_number", "range_decimation", "samples_per_line", "tx_pulse_start_freq",
              "tx_ramp_rate", "tx_pulse_length", "rank", "pri", "swst", "swl", "rx_channel_id")


def central_headers(url, first_pri, start=START, stop=STOP):
    lead, _ = get(url, (0, HEAD))
    starts = [i for i, _, _ in packet_windows(lead.decode("ascii"))]
    assert len(starts) >= 4
    row_size = median(np.diff(starts))
    lo = int(starts[0] + start * row_size) - (16 << 10)
    hi = int(starts[0] + stop * row_size) + (16 << 10)
    middle, _ = get(url, (lo, hi))
    pulses = [row for _, _, row in packet_windows(middle.decode("ascii"))
              if first_pri + start <= row["pri_count"] < first_pri + stop]
    assert [row["pri_count"] for row in pulses] == list(range(first_pri + start, first_pri + stop))
    first = pulses[0]
    assert all(p["signal_type_name"] == "echo" and p["sync_marker_valid"] and not p["error_flag"]
               and all(p[k] == first[k] for k in FIXED_KEYS) for p in pulses)
    assert first["swath_number"] == 12
    origin = int(GPS_EPOCH.timestamp()) + first["coarse_time"] - GPS_MINUS_UTC_2024
    offsets = np.array([p["coarse_time"] - first["coarse_time"] + p["fine_time"] for p in pulses])
    assert np.max(abs(np.diff(offsets) - first["pri"])) < 2.e-5
    return pulses, origin, offsets, len(lead) + len(middle), [[0, HEAD], [lo, hi]]


def listing_sizes(path):
    listing, _ = get(API + path + "/c?recursive=true&limit=200", max_full_bytes=128 << 10)
    keys = {tuple(map(int, f["path"].split("/")[-2:])): int(f["size"]) for f in json.loads(listing)}
    return keys, len(listing)


def chunk_indices(echo_metadata, start, stop):
    shape = tuple(echo_metadata["shape"])
    cy, cx = echo_metadata["chunk_grid"]["configuration"]["chunk_shape"]
    return tuple(product(range(start // cy, (stop - 1) // cy + 1),
                         range((shape[1] + cx - 1) // cx)))


def waveform(path, echo_metadata, inventory, start=START, stop=STOP, listed=None):
    shape = tuple(echo_metadata["shape"])
    cy, cx = echo_metadata["chunk_grid"]["configuration"]["chunk_shape"]
    codecs = echo_metadata["codecs"]
    assert echo_metadata["data_type"] == "complex64" and shape == tuple(inventory["echo_shape"])
    assert codecs == [{"name": "bytes", "configuration": {"endian": "little"}},
                      {"name": "zstd", "configuration": {"level": 0, "checksum": False}}]
    names, listing_size = listing_sizes(path) if listed is None else (listed, 0)
    needed = chunk_indices(echo_metadata, start, stop)
    planned = sum(names[idx] for idx in needed)
    if (start, stop) == (START, STOP):
        assert planned == 5317262 == inventory["central_64_full_fast_time_compressed_bytes"]
        assert len(needed) == 16 == inventory["central_64_full_fast_time_chunk_objects"]

    def block(idx):
        y, x = idx
        payload, _ = get(BASE + path + f"/c/{y}/{x}", max_full_bytes=names[idx])
        if len(payload) != names[idx]:
            raise ValueError("Unexpected clean echo object length")
        decoded = zstandard.ZstdDecompressor().decompress(payload, max_output_size=cy * cx * 8)
        if len(decoded) != cy * cx * 8:
            raise ValueError("Unexpected decoded chunk shape")
        return idx, np.frombuffer(decoded, dtype="<c8").reshape(cy, cx), sha256(payload).hexdigest()

    out = np.empty((stop - start, shape[1]), dtype="<c8")
    covered = np.zeros(out.shape, dtype=bool)
    hashes = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for (y, x), z, digest in pool.map(block, needed):
            y0, y1 = max(y * cy, start), min((y + 1) * cy, stop)
            x0, x1 = x * cx, min((x + 1) * cx, shape[1])
            sl = slice(y0 - start, y1 - start), slice(x0, x1)
            if covered[sl].any():
                raise ValueError("Clean echo chunks overlap within the selected window")
            out[sl] = z[y0 - y * cy:y1 - y * cy, :x1 - x0]
            covered[sl] = True
            hashes[f"{y}/{x}"] = digest
    assert covered.all() and np.isfinite(out).all() and out.imag.any() and out.real.any()
    return out, planned, hashes, listing_size


def prepare(scratch=None):
    parent = json.loads((GEOMETRY / "timing_20241026_public_crosscheck.json").read_bytes())
    selected = json.loads((GEOMETRY / "october_narrow_route.json").read_bytes())
    volume = json.loads((GEOMETRY / "echo_inventory.json").read_bytes())["days"][DATE]
    inventory = next(x for x in volume["groups"] if x["index"] == GROUP)
    assert selected["group"] == GROUP and selected["polarization"] == "VV" and selected["swath"] == "IW3"
    assert selected["central_64_rows_start_inclusive_stop_exclusive"] == [START, STOP]
    point = next(x for x in parent["groups"] if x["index"] == GROUP)
    url = BASE + ASSETS[DATE] + f"/burst_{GROUP}"
    packets, epoch, offsets, headers, reads = central_headers(url + "/zarr.json", point["first_last_pri_count"][0])
    header, _ = get(url + "/echo/zarr.json")
    raw, transferred, sha, listing = waveform(
        ASSETS[DATE] + f"/burst_{GROUP}/echo", json.loads(header), inventory)
    p = packets[0]
    assert raw.shape == (len(packets), p["samples_per_line"])
    fs_hz, ref = chirp(p)
    rc = matched(raw, ref)
    taper = np.hanning(len(rc))
    taper /= np.linalg.norm(taper)
    rd = doppler(rc, taper)
    power = abs(rd)**2
    wrong_power = abs(doppler(matched(raw, ref.conj()), taper))**2
    check = verify(raw, ref, rc, taper, rd)
    nominal_delay = p["rank"] * p["pri"] + p["swst"]
    hz = np.fft.fftshift(np.fft.fftfreq(len(rc), p["pri"]))
    lag = np.arange(rc.shape[1])
    peak = np.unravel_index(np.argmax(power), power.shape)
    receipt = {
        "date": DATE, "group": GROUP, "swath": "IW3", "polarization": "VV",
        "rows_start_inclusive_stop_exclusive": [START, STOP],
        "first_utc": utc(packets[0]).isoformat(), "last_utc": utc(packets[-1]).isoformat(),
        "first_last_pri_count": [packets[0]["pri_count"], packets[-1]["pri_count"]],
        "received_bytes": {"clean_echo": transferred, "central_packet_metadata": headers,
                           "echo_schema": len(header), "signed_instrument_listing": listing},
        "clean_echo_input_sha256": sha256(raw.tobytes()).hexdigest(),
        "compressed_chunk_sha256_by_index": sha,
        "group_header_byte_ranges_start_inclusive_stop_exclusive": reads,
        "observation": {"raw_shape": list(raw.shape), "rc_shape": list(rc.shape),
                        "nominal_chirp_samples": len(ref), "rd_shape": list(power.shape),
                        "fs_hz": fs_hz, "rank": p["rank"], "pri_s": p["pri"], "swst_s": p["swst"],
                        "nominal_first_delay_s": nominal_delay, "slant_range_step_m": C_M_S / (2 * fs_hz),
                        "signed_doppler_spacing_hz": hz[1] - hz[0],
                        "chirp_start_hz": p["tx_pulse_start_freq"],
                        "chirp_ramp_hz_per_s": p["tx_ramp_rate"]},
        "direct_validation": check,
        "powers": {"true_to_conjugate_chirp_total_db": float(10*np.log10(power.sum()/wrong_power.sum())),
                   "true_to_conjugate_chirp_peak_db": float(10*np.log10(power.max()/wrong_power.max())),
                   "strongest_peak_native_lag": int(peak[1]),
                   "strongest_peak_centered_doppler_bin": int(peak[0] - len(rc)//2),
                   "strongest_peak_doppler_hz": float(hz[peak[0]])},
        "has_geolocation_or_object_association": False,
        "ground_truth_read": False, "formal_confirmation_scored": False,
    }
    if scratch is not None:
        scratch.parent.mkdir(parents=True, exist_ok=True)
        temp = scratch.with_suffix(".part")
        with temp.open("xb") as writer:
            np.savez(writer, rc=rc.astype("<c8"), rd_power=power.astype("<f4"),
                     pulse_utc_s=epoch + offsets, pulse_utc_origin_s=np.int64(epoch),
                     pulse_utc_offset_s=offsets, fs_hz=fs_hz,
                     rank=p["rank"], pri=p["pri"], swst=p["swst"], tau_origin_s=nominal_delay,
                     delay_s=nominal_delay + lag/fs_hz, slant_range_m=(nominal_delay + lag/fs_hz)*C_M_S/2,
                     doppler_hz=hz, pulse_rows=np.arange(START, STOP), hann_unit_norm=taper,
                     raw_group=np.int64(GROUP), chirp_length_samples=np.int64(len(ref)))
        temp.replace(scratch)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "measurement.json")
    args = parser.parse_args()
    args.output.write_text(json.dumps(prepare(args.scratch), indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
