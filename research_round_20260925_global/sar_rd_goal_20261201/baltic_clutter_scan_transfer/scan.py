"""Check whether a folded Doppler offset transfers across Baltic raw bursts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "baltic_full64_signal_validation"))
import validate_bursts as wave
from range_geometry import official_orbit

GROUPS = (25, 31)
ROWS = tuple(range(16))
FAST_BLOCKS = (3, 4)
PULSES = 64
BINS = 512
WAVE_CAP = 21_000_000
C = 299_792_458.0
HANN = np.hanning(PULSES)[:, None]
CLOCK_DERIVATIVE_S = .01
BIAS_REFERENCE_DEG = .05


def load(folder, filename):
    return json.loads((PUBLIC / folder / filename).read_bytes())


def wrap(value, prf):
    return (value + prf / 2) % prf - prf / 2


def range_pulse_offsets(start, count, raw):
    offset = (len(raw) - count) // 2
    if offset < 0:
        raise ValueError("Storage row has too few actual pulses")
    return start + offset, raw[offset:offset + count].astype(np.complex128)


def numerics(raw, chirp):
    rc = fftconvolve(raw, chirp[::-1].conj()[None, :], mode="valid", axes=1)
    if not np.isfinite(rc).all():
        raise ValueError("Matched-filter output contains nonfinite numbers")
    # A direct coherent sum checks the lag convention at both sides of both bands.
    starts = (128, rc.shape[1] - 640)
    picked = (starts[0], starts[0] + BINS - 1, starts[1], starts[1] + BINS - 1)
    scale = np.max(np.abs(rc))
    assert scale > 0 and starts[0] + BINS <= starts[1]
    residual = max(abs(np.vdot(chirp, raw[p, j:j + len(chirp)]) - rc[p, j])
                   for p in (2, 31, 62) for j in picked) / scale
    assert residual < 2e-12
    return [rc[:, j:j + BINS] for j in starts], float(residual)


def gamma(z, pair_phase, scale_columns):
    if scale_columns:
        power = np.mean(abs(z)**2, axis=0)
        floor = np.quantile(power, .25)
        assert floor > 0
        z = z / np.sqrt(np.maximum(power, floor))
    weighted = HANN * z
    left, right = weighted[:-1], weighted[1:]
    products = np.sum(left.conj() * right, axis=1)
    denom = np.sqrt(np.sum(abs(left)**2) * np.sum(abs(right)**2))
    assert denom > 0
    reference = np.sum(products)
    power = np.sum(abs(np.fft.fft(weighted, n=2 * PULSES, axis=0, norm="ortho"))**2, axis=1)
    moment = np.dot(power, np.exp(2j * np.pi * np.arange(len(power)) / len(power)))
    err = float(abs(moment - reference) / denom)
    assert err < 2e-12
    return (np.sum(products * pair_phase) / denom, np.sum(products * pair_phase.conj()) / denom,
            reference / denom, err)


def analyze_row(row, cfg, stock, valid, chirp, orbit, instrument):
    g = cfg["group"]
    nrows, ncols = cfg["chunk_shape"]
    begin = nrows * row
    count = min(nrows, cfg["shape"][0] - begin)
    columns = []
    nbytes = 0
    for col in FAST_BLOCKS:
        expected = stock[(row, col)]
        part, receipt = wave.retrieve(g, row, col, expected, (count, ncols), (nrows, ncols))
        if receipt["state"] != "read_decoded" or part is None or receipt["bytes"] != expected:
            raise OSError(f"Bounded science object read failed, group {g}, row {row}, column {col}")
        columns.append(part)
        nbytes += receipt["bytes"]
    sample0, raw = range_pulse_offsets(begin, PULSES, np.concatenate(columns, axis=1))
    assert valid[sample0:sample0 + PULSES].all() and np.isfinite(raw).all()
    rc_bands, direct_error = numerics(raw, chirp)

    pri = cfg["pri_seconds"]
    prf = 1 / pri
    pulse_center = sample0 + (PULSES - 1) / 2
    zero = wave.stamp(cfg["first_utc"])
    center = zero + timedelta(seconds=pulse_center * pri)
    earlier = orbit(center - timedelta(seconds=CLOCK_DERIVATIVE_S))
    later = orbit(center + timedelta(seconds=CLOCK_DERIVATIVE_S))
    velocity = np.linalg.norm(later - earlier) / (2 * CLOCK_DERIVATIVE_S)
    carrier = instrument["common_instrument_values"]["radarFrequency"]
    scale = 2 * velocity * carrier / C
    t = (sample0 + np.arange(1, PULSES) - .5 - (cfg["shape"][0] - 1) / 2) * pri
    steer = instrument["iw3_azimuth_steering_rate_deg_per_second"] * t
    pair_phase = np.exp(-2j * np.pi * scale * np.sin(np.deg2rad(steer)) * pri)
    versions = {}
    for kind in ("balanced", "unweighted"):
        each = {}
        for name, band in zip(("left", "right"), rc_bands, strict=True):
            pos, neg, original, err = gamma(band, pair_phase, scale_columns=kind == "balanced")
            each[name] = {"residual_hz": float(np.angle(pos) * prf / (2 * np.pi)),
                          "reversed_residual_hz": float(np.angle(neg) * prf / (2 * np.pi)),
                          "raw_principal_hz": float(np.angle(original) * prf / (2 * np.pi)),
                          "nominal_deramped_coherence": float(abs(pos)), "lag1_fft_error": err}
        versions[kind] = each
    return {"row": row, "start_pulse": sample0, "science_bytes": nbytes, "model_center_utc": center.isoformat(),
            "slant_matched_filter_relative_error": direct_error, "frequency_at_point05_deg": scale * np.sin(np.deg2rad(BIAS_REFERENCE_DEG)),
            "scores": versions}


def aggregate(entries, prf):
    fit = [entry["scores"]["balanced"]["left"] for entry in entries[25] if entry["row"] % 2 == 0]
    accepted = [row["residual_hz"] for row in fit if row["nominal_deramped_coherence"] >= .05]
    resultant = np.mean(np.exp(2j * np.pi * np.array(accepted) / prf)) if accepted else 0j
    offset = float(np.angle(resultant) * prf / (2 * np.pi))
    admitted = len(accepted) >= 6 and abs(resultant) >= .50
    validation = {"25_left_odd": ([r for r in entries[25] if r["row"] % 2], "left"),
                  "25_right": (entries[25], "right"),
                  "31_left": (entries[31], "left"),
                  "31_right": (entries[31], "right")}
    metrics = {}
    for name, (records, band) in validation.items():
        metrics[name] = {}
        for algorithm in ("balanced", "unweighted"):
            signal = [r["scores"][algorithm][band] for r in records]
            residual = np.array([r["residual_hz"] for r in signal])
            reversed_model = [r["reversed_residual_hz"] for r in signal]
            estimate = np.abs(wrap(residual - offset, prf))
            error_limit = min(r["frequency_at_point05_deg"] for r in records)
            npcts = lambda u: np.quantile(np.abs(u), [.50, .90]).tolist()
            metrics[name][algorithm] = {
                "n": len(signal),
                "median_coherence": float(np.median([r["nominal_deramped_coherence"] for r in signal])),
                "nominal_median_p90_hz": npcts(residual),
                "reversed_median_p90_hz": npcts(reversed_model),
                "offset_corrected_median_p90_hz": npcts(estimate),
                "offset_corrected_role": "admitted_folded_calibration" if admitted else "unadmitted_counterfactual",
                "point05_deg_hz_min": float(error_limit),
            }
    fits = [r["balanced"] for r in metrics.values()]
    transferred = admitted and all(r["offset_corrected_median_p90_hz"][0] < r["nominal_median_p90_hz"][0]
                                   and r["offset_corrected_median_p90_hz"][1] <= r["point05_deg_hz_min"] for r in fits)
    return {"folded_fit_used_n_of_8": len(accepted), "folded_fit_coherence": float(abs(resultant)),
            "folded_offset_hz": offset, "fit_admitted": bool(admitted),
            "heldout": metrics, "transfer_criterion_met": bool(transferred),
            "absolute_doppler_resolved": False}


def run():
    groups = {r["group"]: r for r in load("baltic_rf_free_coverage", "coverage.json")["groups"]}
    plan = load("baltic_sea_chunk_support", "chunk_support.json")
    instrument = load("baltic_ground_search", "official_auxiliary.json")
    orbit, orbit_receipt = official_orbit()
    metadata = wave.Reader()
    stocks = {g: wave.inventory(metadata, g, plan, groups[g]) for g in GROUPS}
    planned = sum(stocks[g][(r, c)] for g in GROUPS for r in ROWS for c in FAST_BLOCKS)
    if planned > WAVE_CAP:
        raise ValueError("Read budget exceeds the precommitted science bound")
    wave.source.LIMIT = max(stocks[g][(r, c)] for g in GROUPS for r in ROWS for c in FAST_BLOCKS)
    entries = {}
    headers = {}
    prfs = {1/groups[g]["pri_seconds"] for g in GROUPS}
    prf, = prfs
    for g in GROUPS:
        ok, chirp, headers[g] = wave.collect_packet_metadata(metadata, groups[g])
        assert ok.all()
        with ThreadPoolExecutor(6) as pool:
            jobs = [pool.submit(analyze_row, r, groups[g], stocks[g], ok, chirp, orbit, instrument) for r in ROWS]
            entries[g] = [job.result() for job in jobs]
        print(f"Public group {g}: {len(entries[g])} measured rows, {sum(row['science_bytes'] for row in entries[g])} bytes", flush=True)
    assert sum(row["science_bytes"] for rows in entries.values() for row in rows) == planned
    return {"science_bytes": planned, "metadata_bytes": metadata.used + orbit_receipt["orbit_transport_received_bytes"],
            "instrument_source": instrument["archive_name"], "orbit": orbit_receipt, "prf_hz": prf,
            "packet_header_evidence": headers, "receipts": entries, "read_candidate_or_ship_labels": False,
            "formal_confirmation_scored": False, "physical_search_area_estimated": False,
            "protocol_sha256": sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
            "method": aggregate(entries, prf)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new aggregate result path")
    result = run()
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, allow_nan=False, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps(result["method"], ensure_ascii=False), flush=True)
