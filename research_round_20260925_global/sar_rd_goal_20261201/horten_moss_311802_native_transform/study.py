"""Decode a bounded open Sentinel-1D 0C85 VH range in RAM and verify native RD."""

from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import requests
from scipy.signal import fftconvolve
from sentinel1decoder import _headers as headers, _sentinel1decoder as decoder, constants as c
from sentinel1decoder.utilities import range_dec_to_sample_rate


HERE = Path(__file__).resolve().parent
URL = ("https://nbstds.met.no/thredds/fileServer/nbsArchive/S1D/2026/12/06/IW/"
       "S1D_IW_RAW__0SDV_20261206T165344_20261206T165416_005787_00B231_0C85.zip")
BEGIN, END = 94_821_275, 95_323_854
ORIGIN = "36356df170ce217948981e9c6950da18786287e2cd046ec5b75c30fb5770a771"
UTC_ANNOTATION = ("2026-12-06T16:53:47.999062+00:00", "2026-12-06T16:53:48.020424+00:00")
UTC_NOMINAL_BURST = ("2026-12-06T16:53:46.466957+00:00", "2026-12-06T16:53:49.552347+00:00")
GPS_EPOCH = datetime(1980, 1, 6, tzinfo=timezone.utc)
WIDTH, PACKETS = 512, 32
MATCHED = {
    "begin": 77_067_427, "end": 77_563_894,
    "sha256": "5afd9582111e6090861caaf664a225122021b6673a25d3a6f448c4f67d6c6bd3",
    "utc": ("2026-12-06T16:53:47.229271+00:00", "2026-12-06T16:53:47.247337+00:00"),
    "swath": 10,
}
CONTROL = {"begin": BEGIN, "end": END, "sha256": ORIGIN, "utc": UTC_ANNOTATION, "swath": 11}


def retrieve(window):
    begin, end = window["begin"], window["end"]
    with requests.get(URL, headers={"Range": f"bytes={begin}-{end}", "Accept-Encoding": "identity"},
                      auth=lambda r: r, timeout=(9, 30), stream=True) as reply:
        content = reply.headers.get("Content-Range", "")
        if reply.status_code != 206 or not re.fullmatch(rf"bytes {begin}-{end}/1598819353", content):
            raise ValueError("Unexpected public range response")
        raw = reply.raw.read(end - begin + 2)
    if len(raw) != end - begin + 1 or sha256(raw).hexdigest() != window["sha256"]:
        raise ValueError("Previously verified compressed science packet bytes changed")
    return raw, content


def envelopes(raw):
    offset = 0
    rows, data = [], []
    while offset < len(raw):
        length = int.from_bytes(raw[offset + 4:offset + 6], "big") + 7
        frame = raw[offset:offset + length]
        if len(frame) != length or length <= 68 or frame[12:16] != bytes.fromhex("352ef853"):
            raise ValueError("Malformed or truncated space packet")
        rows.append(headers.decode_secondary_header(frame[6:68]))
        data.append(frame[68:])
        offset += length
    if len(rows) != PACKETS:
        raise ValueError("Expected the pinned 32 packet sequence")
    return rows, data


def invariant(rows, k):
    values = {row[k] for row in rows}
    if len(values) != 1:
        raise ValueError(f"Unexpected change in the packet field {k}")
    return next(iter(values))


def analyze(raw, window):
    rows, payload = envelopes(raw)
    ordered = lambda key: [row[key] for row in rows]
    if (any(ordered(c.ERROR_FLAG_FIELD_NAME)) or invariant(rows, c.SIGNAL_TYPE_FIELD_NAME) != 0
            or invariant(rows, c.DATA_TAKE_ID_FIELD_NAME) != 23356000
            or invariant(rows, c.BAQ_MODE_FIELD_NAME) not in (12, 13, 14)):
        raise ValueError("Recorded range is not a clean echo run from the pinned datatake")
    counters = ordered(c.PRI_COUNT_FIELD_NAME)
    if any(b - a != 1 for a, b in zip(counters, counters[1:])):
        raise ValueError("Incomplete native PRI sequence")
    utc = [GPS_EPOCH + timedelta(seconds=row[c.COARSE_TIME_FIELD_NAME] - 18 + row[c.FINE_TIME_FIELD_NAME])
           for row in rows]
    before, after = map(datetime.fromisoformat, UTC_NOMINAL_BURST)
    annotation = list(map(datetime.fromisoformat, window["utc"]))
    if invariant(rows, c.SWATH_NUM_FIELD_NAME) != window["swath"]:
        raise ValueError("Physical swath differs from prior header check")
    if not before < utc[0] <= utc[-1] < after:
        raise ValueError("Instrument packet time does not intersect the focused burst metadata time")
    errors = [abs((x - y).total_seconds()) for x, y in zip((utc[0], utc[-1]), annotation, strict=True)]
    if max(errors) > 2e-5:
        raise ValueError("Instrument and original annotation chronologies disagree")
    q = invariant(rows, c.NUM_QUADS_FIELD_NAME)
    array = np.asarray(decoder.decode_batched_fdbaq_packets(payload, q), dtype=np.complex128)
    independent = np.asarray([decoder.decode_single_fdbaq_packet(sample, q) for sample in payload])
    if array.shape != (PACKETS, q * 2) or not np.array_equal(independent, array) or not np.isfinite(array).all():
        raise ValueError("FDBAQ batch and packet-wise outputs differ")
    decimation = invariant(rows, c.RANGE_DEC_FIELD_NAME)
    fs = range_dec_to_sample_rate(decimation)
    pulse_width = invariant(rows, c.TX_PULSE_LEN_FIELD_NAME)
    chirp_rate = invariant(rows, c.TX_RAMP_RATE_FIELD_NAME)
    starting_hz = invariant(rows, c.TX_PULSE_START_FREQ_FIELD_NAME)
    pri = invariant(rows, c.PRI_FIELD_NAME)
    n = round(pulse_width * fs)
    t = np.arange(n) / fs
    pulse = np.exp(2j * np.pi * (starting_hz * t + .5 * chirp_rate * t**2)) / np.sqrt(n)
    first = (array.shape[1] - n + 1 - WIDTH) // 2
    if first < 0:
        raise ValueError("Native samples cannot support the 512-column control")
    subset = array[:, first:first + n + WIDTH - 1]
    compressed = fftconvolve(subset, pulse.conj()[None, ::-1], mode="valid", axes=1)
    apodized = compressed * np.hanning(PACKETS)[:, None]
    rd = np.fft.fftshift(np.fft.fft(apodized, axis=0, norm="ortho"), axes=0)
    range_residual = max(abs(compressed[i, j] - np.vdot(pulse, subset[i, j:j+n]))
                         for i, j in [(0, 0), (7, 219), (31, 511)]) / abs(compressed).max()
    freq_bins = np.fft.fftshift(np.fft.fftfreq(PACKETS))
    direct = np.exp(-2j * np.pi * freq_bins[:, None] * np.arange(PACKETS)[None, :]) @ apodized / np.sqrt(PACKETS)
    doppler_error = float(abs(direct - rd).max() / abs(rd).max())
    if not np.isfinite(rd).all() or not (abs(rd) > 0).all() or max(range_residual, doppler_error) >= 2e-12:
        raise ValueError("Range–Doppler numerical cross-check failed")
    return {"decoded_iq_shape": list(array.shape), "decoded_by_two_library_paths_equal": True,
            "rd_shape": list(rd.shape), "finite_nonzero_rd_coefficients": int(rd.size),
            "verified_packet_centers_utc": [utc[0].isoformat(), utc[-1].isoformat()],
            "maximum_header_annotation_delta_seconds": max(errors),
            "actual_space_packet_swath_byte": invariant(rows, c.SWATH_NUM_FIELD_NAME),
            "instrument_packet_data_take_code": invariant(rows, c.DATA_TAKE_ID_FIELD_NAME),
            "range_decimation_code": decimation, "native_PRI_seconds": pri, "native_sampling_hz": fs,
            "first_valid_control_sample_index": first, "reference_pulse_samples": n,
            "slant_range_sample_spacing_m": c.SPEED_OF_LIGHT_MPS / (2 * fs),
            "azimuth_doppler_sample_spacing_hz": 1 / (PACKETS * pri),
            "direct_range_inner_product_peak_relative_error": float(range_residual),
            "explicit_doppler_matrix_peak_relative_error": doppler_error,
            "spatial_reconciliation": "UTC agreement; no point-to-RD geolocation or local antenna support test"}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    results = {}
    for name, setup in (("matched_iw1", MATCHED), ("overlapping_clock_wrong_swath_iw2_control", CONTROL)):
        raw, content = retrieve(setup)
        results[name] = {"content_range": content, "science_bytes": len(raw), "science_sha256": setup["sha256"],
                         "fields": analyze(raw, setup)}
    receipt = {"source_url": URL, "independent_formal_water_km2": 0, "native_rd": results,
               "matched_scope": "instrument IW1 echo run and documented 311802 catalogue UTC; geolocation pending",
               "protocol_sha256": sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
               "correct_swath_addendum_sha256": sha256((HERE/"SWATH_CHECK_ZH.md").read_bytes()).hexdigest()}
    body = (json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    args.output.write_bytes(body)
    print(sha256(body).hexdigest())
