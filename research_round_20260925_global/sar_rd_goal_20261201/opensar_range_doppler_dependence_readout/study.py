"""Measure range–Doppler dependence on the exact geographic object cohort without fitting."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.special import rel_entr
from sklearn.metrics import roc_auc_score


HERE = Path(__file__).resolve().parent
GEO = runpy.run_path(str(HERE.parent / "opensar_iw3_geo_holdout/study.py"))
REFERENCE = GEO["REFERENCE"]
LEGACY_FEATURES = REFERENCE["feature_sets"]
MODES = ("js", "factorized_concentration", "old_brightness")
BUDGETS = (1, 3, 5)


def measure(signal, rate):
    if signal.shape != (128, 33) or not np.iscomplexobj(signal) or not np.isfinite(signal).all():
        raise ValueError("Expected a fully observed complex VH window")
    power = np.abs(np.fft.fft(signal[32:96] * np.hanning(64)[:, None], norm="ortho", axis=0)) ** 2
    binned = power.reshape(16, 4, 33).sum(axis=1)
    joint = binned / binned.sum()
    range_mass = joint.sum(axis=0)
    frequency_mass = joint.sum(axis=1)
    null = np.multiply.outer(frequency_mass, range_mass)
    discrepancy = max(abs(null.sum() - 1.0), np.max(np.abs(null.sum(axis=0) - range_mass)),
                      np.max(np.abs(null.sum(axis=1) - frequency_mass)))
    if not np.isfinite(discrepancy) or discrepancy > 1e-12:
        raise ValueError("Rank-1 control did not preserve linear marginals")
    mixed = (joint + null) / 2
    divergence = float((rel_entr(joint, mixed).sum() + rel_entr(null, mixed).sum()) / 2)
    zero_check = float(rel_entr(null, null).sum())
    if not np.isfinite(divergence) or not -1e-12 <= divergence <= np.log(2) + 1e-12 or zero_check != 0.0:
        raise ValueError("Unexpected Jensen–Shannon range or factorized null check")
    brightness = float(LEGACY_FEATURES(signal, rate)["brightness"][0])
    return {"js": max(divergence, 0.0), "factorized_concentration": float(np.square(null).sum()),
            "old_brightness": brightness, "null_js": zero_check, "maximum_linear_marginal_error": float(discrepancy)}


def numeric(rows, mode):
    values = np.array([row[3][mode] for row in rows])
    roles = np.array([row[2] == 1 for row in rows])
    return values, roles


def exact_thresholds(y, score):
    accepted = {0: 0}
    for cutoff in np.unique(score):
        keep = score >= cutoff
        fp = int(np.sum(~y & keep))
        tp = int(np.sum(y & keep))
        accepted[fp] = max(accepted.get(fp, 0), tp)
    return {str(bound): max(tp for fp, tp in accepted.items() if fp <= bound) for bound in (0, 1, 2)}


def result(rows, mode, cuts):
    score, y = numeric(rows, mode)
    stats = {"ships": int(y.sum()), "explicit_nonships": int((~y).sum()),
             "role_score_medians": {"ship": float(np.median(score[y])), "explicit_nonship": float(np.median(score[~y]))},
             "auc": float(roc_auc_score(y, score)), "partial_auc_fpr5": float(roc_auc_score(y, score, max_fpr=.05)),
             "fixed": {key: GEO["summarize"](y, score, value) for key, value in cuts.items()},
             "exact_retrospective_max_ships_by_explicit_nonship_budget": exact_thresholds(y, score)}
    return stats


def dump(file, data):
    raw = (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    file.write_bytes(raw)
    return sha256(raw).hexdigest()


def run(project, data, destination):
    intake = GEO["INTAKE"]["cohort"](project, data)
    labels = GEO["val_labels"](project)
    geometry = GEO["spatial"](project, labels)
    source = GEO["calibration_rows"].__globals__["REFERENCE"]
    # The shared VAL admission code calls feature_sets, so substitute a scorer only during VAL extraction.
    old = source["feature_sets"]
    try:
        source["feature_sets"] = measure
        val = GEO["calibration_rows"](project, labels)
    finally:
        source["feature_sets"] = old
    mothers = np.array([row[0][-4:] for row in val])
    locks = {}
    validation = {}
    for mode in MODES:
        score, y = numeric(val, mode)
        cuts = {str(budget): GEO["lock"](y, score, mothers, budget) for budget in BUDGETS}
        locks[mode] = cuts
        validation[mode] = {m: result([r for r in val if r[0].endswith(m)], mode, cuts) for m in sorted(set(mothers))}
    protocol = sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()
    calibration_hash = dump(destination / "calibration.json", {"protocol_sha256": protocol, "thresholds": locks,
                            "val": validation, "val_no_IW3_known_nonships": True, "geo_overlap": geometry,
                            "number_of_val_rows": len(val), "training_updates": 0})
    held = {}
    evaluated = list(val)
    original_development = [r.features(measure) for r in intake.original if r.product[-4:] not in GEO["HOLD"]]
    expanded_development = original_development + [r.features(measure) for r in intake.added if r.product[-4:] not in GEO["HOLD"]]
    evaluated.extend(expanded_development)
    development = {mode: {"original": result(original_development, mode, {}),
                          "expanded": result(expanded_development, mode, {})} for mode in MODES}
    for name in sorted(GEO["HOLD"]):
        selected = [r for r in intake.original + intake.added if r.product.endswith(name) and r.both_centers_observed]
        held[name] = {}
        for shift in (0, 1):
            rows = [r.features(measure, shift) for r in selected]
            evaluated.extend(rows)
            scopes = {"all": rows, "IW3": [r for r in rows if r[1] == "3"]}
            held[name][str(shift)] = {scope: {mode: result(records, mode, locks[mode]) for mode in MODES}
                                     for scope, records in scopes.items()}
    return {"calibration_sha256": calibration_hash, "maximum_mass_error": max(r[3]["maximum_linear_marginal_error"] for r in evaluated),
            "factorized_null_all_exact_zero": all(r[3]["null_js"] == 0 for r in evaluated),
            "all_scored_windows_with_centers": len(evaluated), "development_no_adjustment": development, "held": held,
            "network_bytes": 0, "test_archive_read": False, "formal_scored_water_km2": 0, "training_updates": 0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    dump(args.output / "receipt.json", run(args.project, args.data, args.output))
