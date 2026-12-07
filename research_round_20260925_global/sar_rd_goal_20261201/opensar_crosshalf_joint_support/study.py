"""Compare cross-half signal support to equal-marginal and frequency displacement controls."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
BASE = runpy.run_path(str(HERE.parent / "opensar_iw3_score_pair_frontier/study.py"))
GEO = BASE["GEO"]
CNN, CONCENTRATION, _ = BASE["NAMES"]
READOUTS = ("aligned", "factorized", "shifted")


def support(signal):
    if signal.shape != (128, 33) or not np.iscomplexobj(signal) or not np.isfinite(signal).all():
        raise ValueError("Expected a fully observed complex 128 by 33 window")
    tapered = signal.reshape(2, 64, 33) * np.hanning(64)[None, :, None]
    power = (np.abs(np.fft.fft(tapered, axis=1, norm="ortho")) ** 2).reshape(2, 16, 4, 33).sum(axis=2)
    sides = np.concatenate((power[:, :, :8], power[:, :, -8:]), axis=2)
    lo = np.maximum(1e-9 * sides.mean(axis=(1, 2)), np.finfo(float).tiny)
    background = np.maximum(np.median(sides, axis=2), lo[:, None])
    contrast = np.log1p(power[:, :, 12:21] / background[:, :, None])
    excess = np.maximum(contrast - np.log(2), 0)
    weights = np.full_like(excess, 1 / (16 * 9))
    mass = excess.sum(axis=(1, 2), keepdims=True)
    np.divide(excess, mass, out=weights, where=mass > 0)
    independent = weights.sum(axis=1, keepdims=True) * weights.sum(axis=2, keepdims=True)
    displaced = (np.roll(weights, 4, axis=1) + np.roll(weights, -4, axis=1)) / 2
    opposite = contrast[::-1]
    values = dict(zip(READOUTS, [float(np.sum(w * opposite) / 2) for w in (weights, independent, displaced)], strict=True))
    marginal_error = max(float(np.max(np.abs(independent.sum(axis=axis) - weights.sum(axis=axis)))) for axis in (1, 2))
    if marginal_error > 1e-12 or not all(np.isfinite(x) for x in values.values()):
        raise ValueError("Control did not preserve the linear weight marginals")
    return values, marginal_error


def features(signal, rate):
    views, error = support(signal)
    return {**BASE["features"](signal, rate), **views, "linear_weight_marginal_error": error}


def scores(rows, model):
    base = BASE["score"](rows, model)
    return {**{k: base[k] for k in (CNN, CONCENTRATION)},
            **{k: np.array([row[3][k] for row in rows]) for k in READOUTS}}


def check_support():
    rng = np.random.default_rng(5038)
    amplitude = rng.normal(size=(128, 33)) + 1j * rng.normal(size=(128, 33))
    x = np.arange(128)
    amplitude[:, 14] += 12 * np.exp(2j * np.pi * 9 * x / 64)
    amplitude[:, 18] += 15 * np.exp(2j * np.pi * 37 * x / 64)
    reference, marginal = support(amplitude)
    for control in (amplitude * (5 - 3j), np.roll(amplitude, 64, axis=0),
                    amplitude * np.exp(2j * np.pi * 16 * x[:, None] / 64)):
        replicated, _ = support(control)
        np.testing.assert_allclose(list(reference.values()), list(replicated.values()), rtol=1e-12, atol=1e-12)
    assert reference["aligned"] > reference["factorized"] and reference["aligned"] > reference["shifted"]
    assert marginal <= 1e-12
    empty, _ = support(np.zeros((128, 33), dtype=np.complex128))
    assert all(x == 0 for x in empty.values())
    return 5


def replay_scope(rows, model, locked, original):
    columns = scores(rows, model)
    roles = np.array([r[2] == 1 for r in rows])
    return {"fixed": BASE["report_lock"](columns, roles, locked, original),
            "retrospective": BASE["oracle"](columns, roles)["threshold_family"]}


def same_reference(calibrated, a, b):
    for name in (CNN, CONCENTRATION, f"{CNN}__{CONCENTRATION}__or"):
        if json.loads(json.dumps(calibrated[name])) != a["rules"][name]:
            raise ValueError(f"Author validation working point changed: {name}")
    if not a["original_5pct_single_cut"][CNN] == b["thresholds"]["equal_object"]["thresholds"]["5"]:
        raise ValueError("Previous CNN cutoff changed")


def study(project, data, destination):
    synthetic = check_support()
    parent = BASE["read_lock"]("opensar_iw3_exposure_weighting", BASE["PARENT_SHA"])
    previous = BASE["read_lock"]("opensar_iw3_score_pair_frontier",
                                 "54f515dae7d356bd10a418b68a9ac1f23460c086d3ccffddbb5f93bfbd8d6ced")
    original = {k: previous["original_5pct_single_cut"][k] for k in (CNN, CONCENTRATION)}
    # Reuse the established threshold and tie policy with this study's registered score family.
    family = BASE["rule_family"].__globals__
    family["NAMES"] = (CNN, CONCENTRATION, *READOUTS)
    family["PAIRS"] = tuple((CNN, name) for name in (CONCENTRATION, *READOUTS))
    intake = GEO["INTAKE"]["cohort"](project, data)
    model, fingerprints = BASE["model_state"](intake, parent)
    labels = GEO["val_labels"](project)
    geometry = GEO["spatial"](project, labels)
    reference = GEO["calibration_rows"].__globals__["REFERENCE"]
    old = reference["feature_sets"]
    try:
        reference["feature_sets"] = features
        val = GEO["calibration_rows"](project, labels)
    finally:
        reference["feature_sets"] = old
    y = np.array([r[2] == 1 for r in val])
    m = np.array([r[0][-4:] for r in val])
    locked = BASE["lock_on_val"](scores(val, model), y, m)
    # The registered primary combinations use OR and preserve the existing single-score benchmarks.
    locked = {k: v for k, v in locked.items() if v["op"] != "and"}
    same_reference(locked, previous, parent)
    calibration_hash = BASE["dump"](destination / "calibration.json", {
        "locked": locked, "previous_same_val_working_points": True, "parent_fit_sha256": fingerprints,
        "protocol_sha256": sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        "geographic_separation": geometry, "number_of_author_val_iw3_explicit_nonships": 0,
    })
    print(f"Validation working points locked: {calibration_hash}", flush=True)

    evaluated = list(val)
    counts = {}
    previous_raw = (HERE.parent / "opensar_iw3_score_pair_frontier/receipt.json").read_bytes()
    if sha256(previous_raw).hexdigest() != "e0dfe00071ffdaf83f3a477139d5df6f395d0390276d9b8f79b58ecab58b71f4":
        raise ValueError("Previous holdout receipt changed")
    previous_receipt = json.loads(previous_raw)
    for mother in sorted(GEO["HOLD"]):
        counts[mother] = {}
        records = [r for r in intake.original + intake.added if r.product.endswith(mother) and r.both_centers_observed]
        for offset in (0, 1):
            rows = [rec.features(features, offset) for rec in records]
            evaluated.extend(rows)
            counts[mother][str(offset)] = {}
            for scope in ("all", "IW3"):
                subset = rows if scope == "all" else [r for r in rows if r[1] == "3"]
                report = replay_scope(subset, model, locked, original)
                prior = previous_receipt["held"][mother][str(offset)][scope]["fixed"]
                rule = f"{CNN}__{CONCENTRATION}__or"
                if (report["fixed"]["val_selected"][rule] != prior["val_selected"][rule]
                    or report["fixed"]["original_single_thresholds"][CNN] != prior["original_single_thresholds"][CNN]):
                    raise ValueError("Original same-cohort count does not reproduce")
                counts[mother][str(offset)][scope] = report
    return BASE["dump"](destination / "receipt.json", {
        "calibration_sha256": calibration_hash, "held": counts,
        "number_of_verified_support_invariance_and_control_checks": synthetic,
        "max_linear_weight_marginal_error": max(r[3]["linear_weight_marginal_error"] for r in evaluated),
        "val_plus_held_centers": len(evaluated), "same_previous_locked_counts": True,
        "new_model_parameters": 0, "held_score_files_written": 0, "formal_scored_water_km2": 0,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(f"Results: {study(args.project, args.data, args.output)}", flush=True)
