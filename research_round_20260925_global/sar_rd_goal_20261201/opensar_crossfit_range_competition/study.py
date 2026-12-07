"""Score real held-half range controls using already published OpenSAR replay entry points."""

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
READOUTS = ("absolute", "own_band", "common_band")
CENTER = 5
REFERENCE_COLUMNS = [0, 1, 2, 3, 7, 8, 9, 10]


def competition(signal):
    if signal.shape != (128, 33) or not np.iscomplexobj(signal) or not np.isfinite(signal).all():
        raise ValueError("Expected an observed complex 128×33 array")
    tapered = signal.reshape(2, 64, 33) * np.hanning(64)[None, :, None]
    power = (np.abs(np.fft.fft(tapered, axis=1, norm="ortho")) ** 2).reshape(2, 16, 4, 11, 3).sum(axis=(2, 4))
    # Average confirmation power over exactly tied discovery bands.
    selected = power == power.max(axis=1, keepdims=True)
    own = (power[::-1] * selected).sum(axis=1) / selected.sum(axis=1)
    central_selection = selected[:, :, CENTER:CENTER + 1]
    common = (power[::-1] * central_selection).sum(axis=1) / central_selection.sum(axis=1)
    floor = max(float(power.max()) * 1e-9, np.finfo(float).tiny)
    own, common = (np.log(np.maximum(response, floor)).mean(axis=0) for response in (own, common))
    center = float(own[CENTER])
    own_other, common_other = (np.sort(response[REFERENCE_COLUMNS])[-2] for response in (own, common))
    return dict(zip(READOUTS, (center, float(center - own_other), float(center - common_other)), strict=True))


def synthetic():
    rng = np.random.default_rng(21009)
    noise = rng.normal(size=(128, 33)) + 1j * rng.normal(size=(128, 33))
    def tone(cycle):
        return np.exp(2j * np.pi * cycle * np.arange(128) / 64)
    full = noise.copy()
    full[:, 16] += 9 * tone(10)
    full[:, 4] += 18 * tone(42)
    full[:, 28] += 17 * tone(46)
    raw = competition(full)
    assert raw["own_band"] < 0 < raw["common_band"]
    for variant in (full[:, ::-1], np.roll(full, 64, axis=0), full * tone(16)[:, None]):
        np.testing.assert_allclose(list(competition(variant).values()), list(raw.values()), atol=1e-12, rtol=1e-12)
    gain = complex(3, 7)
    amplified = competition(full * gain)
    np.testing.assert_allclose(amplified["absolute"] - raw["absolute"], np.log(abs(gain) ** 2), atol=1e-12)
    np.testing.assert_allclose(list(amplified.values())[1:], list(raw.values())[1:], atol=1e-12)
    empty = competition(np.zeros((128, 33), dtype=np.complex64))
    assert np.isfinite(list(empty.values())).all() and empty["own_band"] == empty["common_band"] == 0
    return 6


def features(signal, rate):
    return {**BASE["features"](signal, rate), **competition(signal)}


def score(rows, model):
    old = BASE["score"](rows, model)
    return {**{name: old[name] for name in (CNN, CONCENTRATION)},
            **{name: np.array([r[3][name] for r in rows]) for name in READOUTS}}


def decision(columns, rule):
    masks = [columns[name] > float(cut) for name, cut in zip(rule["features"], rule["cuts"], strict=True)]
    if rule["op"] == "single":
        return masks[0]
    return np.logical_and(*masks) if rule["op"] == "and" else np.logical_or(*masks)


def study(project, data, output):
    checks = synthetic()
    parent = BASE["read_lock"]("opensar_iw3_exposure_weighting", BASE["PARENT_SHA"])
    preceding = BASE["read_lock"]("opensar_iw3_score_pair_frontier",
                                  "54f515dae7d356bd10a418b68a9ac1f23460c086d3ccffddbb5f93bfbd8d6ced")
    original = {k: preceding["original_5pct_single_cut"][k] for k in (CNN, CONCENTRATION)}
    family = BASE["rule_family"].__globals__
    family["NAMES"] = (CNN, CONCENTRATION, *READOUTS)
    family["PAIRS"] = tuple((CNN, name) for name in (CONCENTRATION, *READOUTS))

    data_set = GEO["INTAKE"]["cohort"](project, data)
    model, fingerprints = BASE["model_state"](data_set, parent)
    labels = GEO["val_labels"](project)
    geography = GEO["spatial"](project, labels)
    reference = GEO["calibration_rows"].__globals__["REFERENCE"]
    previous_features = reference["feature_sets"]
    try:
        reference["feature_sets"] = features
        val = GEO["calibration_rows"](project, labels)
    finally:
        reference["feature_sets"] = previous_features
    roles = np.array([r[2] == 1 for r in val])
    scenes = np.array([r[0][-4:] for r in val])
    locked = BASE["lock_on_val"](score(val, model), roles, scenes)
    for key in (CNN, CONCENTRATION, f"{CNN}__{CONCENTRATION}__or"):
        if json.loads(json.dumps(locked[key])) != preceding["rules"][key]:
            raise ValueError(f"Previous author validation cutoff changed for {key}")
    calibration_hash = BASE["dump"](output / "calibration.json", {
        "rules": locked, "originating_cnn_fit_sha256": fingerprints,
        "protocol_sha256": sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        "geographic_checks": geography, "author_val_iw3_explicit_nonships": 0,
    })
    print(f"Validation lock: {calibration_hash}", flush=True)
    old_raw = (HERE.parent / "opensar_iw3_score_pair_frontier/receipt.json").read_bytes()
    if sha256(old_raw).hexdigest() != "e0dfe00071ffdaf83f3a477139d5df6f395d0390276d9b8f79b58ecab58b71f4":
        raise ValueError("Previous receipt hash changed")
    old = json.loads(old_raw)
    held = {}
    fingerprint_verified_scopes = 0
    for scene in sorted(GEO["HOLD"]):
        records = [r for r in data_set.original + data_set.added if r.product.endswith(scene) and r.both_centers_observed]
        held[scene] = {}
        for center in (0, 1):
            rows = [r.features(features, center) for r in records]
            held[scene][str(center)] = {}
            for scope in ("all", "IW3"):
                subset = rows if scope == "all" else [r for r in rows if r[1] == "3"]
                roles = np.array([r[2] == 1 for r in subset])
                columns = score(subset, model)
                fixed = BASE["report_lock"](columns, roles, locked, original)
                earlier = old["held"][scene][str(center)][scope]["fixed"]
                for key in (CNN, CONCENTRATION, f"{CNN}__{CONCENTRATION}__or"):
                    if earlier["val_selected"][key] != fixed["val_selected"][key]:
                        raise ValueError(f"Published candidate count changed in {scene} {scope} {key}")
                replaced = columns[CNN] >= original[CNN]
                changes = {key: GEO["changes"](roles, replaced, decision(columns, rule)) for key, rule in locked.items()}
                held[scene][str(center)][scope] = {"fixed": fixed, "changes_vs_original_cnn": changes,
                            "retrospective": BASE["oracle"](columns, roles)["threshold_family"]}
                fingerprint_verified_scopes += 1
    return BASE["dump"](output / "receipt.json", {
        "calibration_sha256": calibration_hash, "held": held, "synthetic_checks": checks,
        "published_cnn_and_concentration_replays_verified": fingerprint_verified_scopes,
        "new_fitted_parameters": 0, "network_bytes": 0,
        "formal_scoreable_water_km2": 0, "object_scores_written": 0,
    })


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(f"Result: {study(args.project, args.data, args.output)}", flush=True)
