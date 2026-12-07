"""Assess locked repeat-peak transfer and local normalization on the same real windows."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
COMP = runpy.run_path(str(PUBLIC / "opensar_crossfit_range_competition/study.py"))
BASE, GEO, CNN = (COMP[k] for k in ("BASE", "GEO", "CNN"))
NORMALIZED = ("same_median", "all_median", "same_q75")
BACKGROUNDS = ("same_background", "all_background", "q75_background")
MODES = ("absolute", *BACKGROUNDS, *NORMALIZED)
BASELINE_OR = f"{CNN}__absolute__or"


def local(signal):
    tapered = signal.reshape(2, 64, 33) * np.hanning(64)[None, :, None]
    power = (np.abs(np.fft.fft(tapered, axis=1, norm="ortho")) ** 2).reshape(2, 16, 4, 11, 3).sum(axis=(2, 4))
    center = COMP["CENTER"]
    discovery = power[:, :, center]
    peaks = discovery == discovery.max(axis=1, keepdims=True)
    confirmation = (power[::-1] * peaks[:, :, None]).sum(axis=1) / peaks.sum(axis=1, keepdims=True)
    offcenter = COMP["REFERENCE_COLUMNS"]
    arrays = (confirmation[:, center],
              np.median(confirmation[:, offcenter], axis=1),
              np.median(power[::-1][:, :, offcenter].mean(axis=1), axis=1),
              np.quantile(confirmation[:, offcenter], .75, axis=1))
    floor = max(float(power.max()) * 1e-9, np.finfo(float).tiny)
    a, *others = [float(np.log(np.maximum(x, floor)).mean()) for x in arrays]
    # Match the original absolute score numerically, including summation order.
    old = COMP["competition"](signal)["absolute"]
    if not np.isclose(a, old, rtol=0, atol=1e-12):
        raise ValueError("Original absolute readout was not recovered")
    return dict(zip(MODES, (old, *others, *(old - b for b in others)), strict=True))


def checks():
    rng = np.random.default_rng(20261207)
    z = rng.normal(size=(128, 33)) + 1j * rng.normal(size=(128, 33))
    z[:, 16] += 4 * np.exp(2j * np.pi * .25 * np.arange(128))
    expected = local(z)
    for gain in (10**(-.3), 10**.3, -2 + 1j):
        actual = local(z * gain)
        for key in NORMALIZED:
            np.testing.assert_allclose(expected[key], actual[key], rtol=0, atol=1e-11)
        for key in ("absolute", *BACKGROUNDS):
            np.testing.assert_allclose(actual[key] - expected[key], np.log(abs(gain)**2), atol=1e-11)
    for actual in (local(z[:, ::-1]), local(np.roll(z, 64, axis=0))):
        np.testing.assert_allclose(list(actual.values()), list(expected.values()), rtol=0, atol=1e-11)
    zero = local(np.zeros((128, 33), dtype=np.complex128))
    assert all(np.isfinite(list(zero.values()))) and all(zero[k] == 0 for k in NORMALIZED)
    return 6


def feature(signal, rate):
    return {**BASE["features"](signal, rate), **local(signal)}


def values(rows, model):
    return {CNN: BASE["score"](rows, model)[CNN],
            **{key: np.array([r[3][key] for r in rows]) for key in MODES}}


def evaluate(rows, model, lock, reference_cutoff, absolute_cutoff):
    columns = values(rows, model)
    roles = np.array([r[2] == 1 for r in rows])
    decisions = {k: COMP["decision"](columns, r) for k, r in lock.items()}
    baseline = columns[CNN] >= reference_cutoff
    gains = {
        k: GEO["changes"](roles, baseline, decision) for k, decision in decisions.items()
    }
    levels = {}
    for role in (True, False):
        use = roles == role
        if use.any():
            levels[str(int(role))] = {k: [float(x) for x in np.quantile(columns[k][use], [.25, .5, .75])]
                                     for k in MODES}
    comparison = {key: BASE["tally"](roles, selection) for key, selection in decisions.items()}
    stress = {str(db): BASE["tally"](roles, columns["absolute"] + db * np.log(10) / 10 > absolute_cutoff)
              for db in (-6, 0, 6)}
    return {"measured_log_power_quartiles": levels, "frozen": comparison, "absolute_artificial_gain_control_db": stress,
            "changes_vs_original_cnn": gains}


def same_form(a, b):
    return json.loads(json.dumps(a)) == b


def run(project, data, output):
    checked = checks()
    original = BASE["read_lock"]("opensar_crossfit_range_competition",
                                  "1e57c0a5e6950ff01d8f853cdcaef6bd6c3979d40e2e1358a759e9f5cbeefea6")
    parent = BASE["read_lock"]("opensar_iw3_exposure_weighting", BASE["PARENT_SHA"])
    old_rule = original["rules"]
    reference_cutoff = parent["thresholds"]["equal_object"]["thresholds"]["5"]
    absolute_cutoff = float(old_rule["absolute"]["cuts"][0])
    family = BASE["rule_family"].__globals__
    family["NAMES"] = (CNN, "absolute", *NORMALIZED)
    family["PAIRS"] = tuple((CNN, name) for name in ("absolute", *NORMALIZED))

    intake = GEO["INTAKE"]["cohort"](project, data)
    model, fingerprints = BASE["model_state"](intake, parent)
    if fingerprints != original["originating_cnn_fit_sha256"]:
        raise ValueError("Original fitted model fingerprints changed")
    labels = GEO["val_labels"](project)
    footprint = GEO["spatial"](project, labels)
    geo_reader = GEO["calibration_rows"].__globals__["REFERENCE"]
    saved = geo_reader["feature_sets"]
    try:
        geo_reader["feature_sets"] = feature
        val = GEO["calibration_rows"](project, labels)
    finally:
        geo_reader["feature_sets"] = saved
    scene = np.array([r[0][-4:] for r in val])
    y = np.array([r[2] == 1 for r in val])
    locked = BASE["lock_on_val"](values(val, model), y, scene)
    for key in (CNN, "absolute", BASELINE_OR, f"{CNN}__absolute__and"):
        if not same_form(locked[key], old_rule[key]):
            raise ValueError(f"Old threshold changed on the same author validation inputs: {key}")
    calibration_hash = BASE["dump"](output / "calibration.json", {
        "rules": locked, "three_cnn_fit_sha256": fingerprints, "geographic_checks": footprint,
        "proto_sha256": sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        "val_iw3_explicit_nonships": 0,
    })
    print(f"Locked before reading public author TEST: {calibration_hash}", flush=True)
    vals = {m: evaluate([r for r in val if r[0].endswith(m)], model, locked, reference_cutoff, absolute_cutoff)
            for m in ("CD9E", "710B")}
    held = {}
    for m in sorted(GEO["HOLD"]):
        loc = [r for r in intake.original + intake.added if r.product.endswith(m) and r.both_centers_observed]
        held[m] = {}
        for offset in (0, 1):
            rows = [r.features(feature, offset) for r in loc]
            held[m][str(offset)] = {
                scope: evaluate(rows if scope == "all" else [r for r in rows if r[1] == "3"],
                                model, locked, reference_cutoff, absolute_cutoff)
                for scope in ("all", "IW3")
            }

    previous = PUBLIC / "opensar_4681_crossfit_range_replay"
    previous_raw = (previous / "receipt.json").read_bytes()
    if sha256(previous_raw).hexdigest() != "299dea04b106109c75c88fb72d4b6adc405ae0d0bdf743ea2f33c8d569d99ea8":
        raise ValueError("Expected locked author TEST parent receipt")
    prior = json.loads(previous_raw)
    test = runpy.run_path(str(PUBLIC / "opensar_test_frozen_spectral_readout/study.py"))
    library = runpy.run_path(str(PUBLIC / "opensar_test_vh_prefix_rd/study.py"))
    raw, test_label, native, read = test["public_inputs"](library)
    mother = native["mother_product"]
    role_source, origin = test["published_roles"](project, mother)
    if read != prior["read_receipt"] or origin != prior["public_label_identity_receipt"]:
        raise ValueError("Public TEST input checks changed")
    groups, _, _ = test["examples"](raw, test_label, native, library, role_source)
    held["4681"] = {}
    for shift in (0, 1):
        rows = [(mother, "1", r[1], feature(r[3][shift:shift + 128], 0.)) for r in groups["all_45_arrays"]]
        outcome = evaluate(rows, model, locked, reference_cutoff, absolute_cutoff)
        for key in (CNN, "absolute", BASELINE_OR, f"{CNN}__absolute__and"):
            if outcome["frozen"][key] != prior["evaluated"][str(shift)]["fixed"]["val_selected"][key]:
                raise ValueError(f"Previously published TEST replay did not reproduce: {key}")
        held["4681"][str(shift)] = {"IW1": outcome}
    return BASE["dump"](output / "receipt.json", {
        "calibration_sha256": calibration_hash, "author_validation": vals, "held": held, "test_waveform_source": read,
        "synthetic_checks": checked, "formal_scoreable_water_km2": 0,
        "new_model_parameters": 0, "object_scores_written": 0, "verified_reference_on_4681": True,
    })


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(f"Result: {run(args.project, args.data, args.output)}", flush=True)
