"""Measure left/right range-flank disagreement without updating an alarm rule."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.special import rel_entr


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
GEO = runpy.run_path(str(PUBLIC / "opensar_iw3_geo_holdout/study.py"))
DEPENDENCE = runpy.run_path(str(PUBLIC / "opensar_range_doppler_dependence_readout/study.py"))
BASE_ROOT = PUBLIC / "opensar_range_doppler_dependence_readout"
BASE_SHA = "589307028fc6689508fb5f645f22f4a5489f914a6cb066556c10737ab633bb3a"
METRICS = ("abs_power_db", "spectrum_js_nats", "covariance_frobenius", "diagonal_frobenius")


def covariance(frequencies):
    samples = frequencies.transpose(0, 2, 1).reshape(-1, 4)
    lengths = np.linalg.norm(samples, axis=1, keepdims=True)
    if np.any(lengths <= 0):
        raise ValueError("A background block and column have no power in the prescribed frequencies")
    weighted = samples / lengths
    covariance = weighted.conj().T @ weighted / len(weighted)
    if not np.isfinite(covariance).all() or not np.isclose(np.trace(covariance), 1.0, atol=1e-12, rtol=0):
        raise ValueError("Expected finite normalized local background covariance")
    return covariance


def descriptors(left, right):
    arrays = np.stack((left, right))
    if arrays.shape != (2, 64, 8) or not np.isfinite(arrays).all():
        raise ValueError("Expected two separate real eight-column background supports")
    fourier = abs(np.fft.fft(arrays * np.hanning(64)[None, :, None], axis=1, norm="ortho")) ** 2
    grouped = fourier.reshape(2, 16, 4, 8).sum(axis=(2, 3))
    mass = grouped.sum(axis=1)
    if np.any(mass <= 0):
        raise ValueError("Both disjoint flanks require measured power")
    spectra = grouped / mass[:, None]
    js = float(rel_entr(spectra, spectra.mean(axis=0)).sum() / 2)
    power_db = float(10 * np.log10(mass[0] / mass[1]))
    blocks = arrays.reshape(2, 4, 16, 8)
    blocks = blocks - blocks.mean(axis=2, keepdims=True)
    blocks = np.fft.fft(blocks, axis=2, norm="ortho")
    # The mean-removed DC component is degenerate. Use a declared pair of positive and negative frequencies.
    reduced = blocks[:, :, [1, 2, 14, 15], :]
    delta = covariance(reduced[0]) - covariance(reduced[1])
    return {"abs_power_db": abs(power_db), "signed_left_over_right_db": power_db, "spectrum_js_nats": max(js, 0),
            "covariance_frobenius": float(np.linalg.norm(delta)), "diagonal_frobenius": float(np.linalg.norm(np.diag(delta)))}


def measure(signal, rate):
    if signal.shape != (128, 33) or not np.iscomplexobj(signal):
        raise ValueError("Expected the published 128×33 complex VH input")
    spectra = descriptors(signal[32:96, :8], signal[32:96, 25:])
    score = DEPENDENCE["measure"](signal, rate)["factorized_concentration"]
    return {**spectra, "fixed_margin_concentration": score}


def report(rows, guard, threshold):
    result = {}
    for role in (0, 1):
        a = [row[3] for row in rows if row[2] == role]
        if not a:
            raise ValueError("A reporting group lacks one directed label role")
        fired = [x for x in a if x["fixed_margin_concentration"] >= threshold]
        result[str(role)] = {"objects": len(a), "fixed_existing_alarms": len(fired),
                            "power_difference_gt_3db": sum(x["abs_power_db"] > 3 for x in a),
                            "larger_left_power": sum(x["signed_left_over_right_db"] > 0 for x in a),
                            "background_disagreement": {key: {"median": float(np.median([x[key] for x in a])),
                                                               "above_calibration_guard": sum(x[key] > guard[key] for x in a),
                                                               "existing_alarms_above_guard": sum(x[key] > guard[key] for x in fired)}
                                                        for key in METRICS}}
    return result


def validate_signal_transformations(records):
    largest_error = 0.0
    for row in records:
        left, right = row.signal[32:96, :8], row.signal[32:96, 25:]
        base = descriptors(left, right)
        swapped = descriptors(right, left)
        rotated = descriptors(left.astype(np.complex128) * 2j, right.astype(np.complex128) * -1j)
        errors = [abs(base[key] - swapped[key]) for key in METRICS]
        errors.extend(abs(base[key] - rotated[key]) for key in METRICS if key != "abs_power_db")
        errors.append(abs(base["signed_left_over_right_db"] + swapped["signed_left_over_right_db"]))
        largest_error = max(largest_error, max(errors))
    if largest_error > 1e-6:
        raise ValueError("A paired flank covariance invariance did not hold")
    return largest_error


def write(path, obj):
    raw = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def audit(project, data, output):
    base = (BASE_ROOT / "calibration.json").read_bytes()
    if sha256(base).hexdigest() != BASE_SHA:
        raise ValueError("Unexpected source of the pre-existing alarm cutoff")
    threshold = json.loads(base)["thresholds"]["factorized_concentration"]["5"]
    labels = GEO["val_labels"](project)
    geo = GEO["spatial"](project, labels)
    intake = GEO["INTAKE"]["cohort"](project, data)
    reference = GEO["calibration_rows"].__globals__["REFERENCE"]
    default = reference["feature_sets"]
    try:
        reference["feature_sets"] = measure
        val = GEO["calibration_rows"](project, labels)
    finally:
        reference["feature_sets"] = default
    guards = {}
    for key in METRICS:
        by_scene = {m: sorted(x[3][key] for x in val if x[0].endswith(m) and not x[2]) for m in ("710B", "CD9E")}
        # Smallest observed value that allows at most floor(N / 10) strictly larger sample values.
        guards[key] = max(values[-1 - len(values) // 10] for values in by_scene.values())
    lock = write(output / "calibration.json", {"thresholds": guards, "old_alarm_threshold": threshold,
                 "old_alarm_calibration_sha256": BASE_SHA, "geo_overlap": geo, "ordinary_val_parent_summary": {
                     m: report([r for r in val if r[0].endswith(m)], guards, threshold) for m in ("710B", "CD9E")},
                 "protocol_sha256": sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()})
    held = {}
    error = 0.0
    for mother in sorted(GEO["HOLD"]):
        cases = [r for r in intake.original + intake.added if r.product.endswith(mother) and r.both_centers_observed]
        error = max(error, validate_signal_transformations(cases))
        all_rows = [[r.features(measure, shift) for r in cases] for shift in (0, 1)]
        held[mother] = {}
        for scope in ("IW3", "all"):
            left, right = [[r for r in rows if scope == "all" or r[1] == "3"] for rows in all_rows]
            paired = {}
            for role in (0, 1):
                paired[str(role)] = {
                    key: {"both_above_guard": sum(a[2] == role and min(a[3][key], b[3][key]) > guards[key]
                                                  for a, b in zip(left, right, strict=True)),
                          "one_above_guard": sum(a[2] == role and ((a[3][key] > guards[key]) != (b[3][key] > guards[key]))
                                                 for a, b in zip(left, right, strict=True))} for key in METRICS}
            held[mother][scope] = {"0": report(left, guards, threshold), "1": report(right, guards, threshold),
                                   "paired_centers": paired}
    return {"calibration_sha256": lock, "held": held, "maximum_invariance_absolute_error": error,
            "training_updates": 0, "alarms_updated": 0, "network_bytes": 0, "formal_scored_water_km2": 0}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write(args.output / "receipt.json", audit(args.project, args.data, args.output))
