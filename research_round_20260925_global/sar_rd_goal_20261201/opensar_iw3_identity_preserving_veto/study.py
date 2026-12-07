"""Test an IW3 physical rejection threshold without sacrificing calibration vessel identities."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
IW = runpy.run_path(str(PUBLIC / "opensar_iw3_explicit_calibration/study.py"))
GAIN = runpy.run_path(str(PUBLIC / "opensar_repeat_peak_gain_transport/study.py"))
COMP = GAIN["COMP"]
BASE, GEO = IW["BASE"], IW["GEO"]
UNION = IW["UNION"]
METHODS = ("same_min", "same_mean", "all_min", "q75_min")


def scores(signal):
    t = signal.reshape(2, 64, 33) * np.hanning(64)[None, :, None]
    power = (np.abs(np.fft.fft(t, axis=1, norm="ortho")) ** 2).reshape(2, 16, 4, 11, 3).sum(axis=(2, 4))
    core = COMP["CENTER"]
    bands = power[:, :, core] == power[:, :, core].max(axis=1, keepdims=True)
    compare = (power[::-1] * bands[:, :, None]).sum(axis=1) / bands.sum(axis=1, keepdims=True)
    side = COMP["REFERENCE_COLUMNS"]
    floor = max(float(power.max()) * 1e-9, np.finfo(float).tiny)

    def log(x):
        return np.log(np.maximum(x, floor))

    central = log(compare[:, core])
    diff = central - log(np.median(compare[:, side], axis=1))
    all_diff = central - log(np.median(power[::-1][:, :, side].mean(axis=1), axis=1))
    high_diff = central - log(np.quantile(compare[:, side], 0.75, axis=1))
    return {k: float(v) for k, v in zip(METHODS, (diff.min(), diff.mean(), all_diff.min(), high_diff.min()), strict=True)}


def checks():
    rng = np.random.default_rng(512)
    z = rng.normal(size=(128, 33)) + 1j * rng.normal(size=(128, 33))
    z[:64, 16] += 5 * np.exp(2j * np.pi * np.arange(64) / 8)
    value = scores(z)
    assert value["same_min"] < value["same_mean"]
    np.testing.assert_allclose(value["same_mean"], GAIN["local"](z)["same_median"], atol=1e-12, rtol=0)
    for y in (np.roll(z, 64, axis=0), z[:, ::-1], z * (2 + 1j)):
        np.testing.assert_allclose(list(value.values()), list(scores(y).values()), atol=1e-12, rtol=0)
    assert list(scores(np.zeros((128, 33), dtype=complex)).values()) == [0] * len(METHODS)
    return 6


def features(signal, rate):
    return {**BASE["features"](signal, rate), **scores(signal)}


def subset(rows, model, old):
    predicted = IW["decisions"](BASE["score"](rows, model), old)
    return np.array([r[2] == 1 for r in rows]), predicted, {k: np.array([r[3][k] for r in rows]) for k in METHODS}


def choose(val, ea):
    pooled = {}

    def cutoff(v):
        return float(v.min()) if len(v) else "-inf"

    for name in METHODS:
        author = [q[2][name][q[0] & q[1]] for q in val.values()]
        iw = ea[2][name][ea[0] & ea[1]]
        pooled[name] = {"both": cutoff(np.concatenate([*author, iw])), "ea_only": cutoff(iw)}
    return pooled


def summarize(y, base, x, locks):
    outcomes = {"old": BASE["tally"](y, base), "tested": {}}
    for method, limits in locks.items():
        outcomes["tested"][method] = {}
        for mode, cut in limits.items():
            decision = base & (x[method] >= float(cut))
            outcomes["tested"][method][mode] = {
                "remaining": BASE["tally"](y, decision), "identity_change": GEO["changes"](y, base, decision)
            }
    return outcomes


def run(project, data, output):
    done = checks()
    a = BASE["read_lock"]("opensar_iw3_explicit_calibration",
                          "a4dcecb56eb152a6ec2d94de4dcf57d9d5ab87852f1e1f7cb82e973e9c8f36d4")
    old = a["locks"]["author"][UNION]
    labels = GEO["val_labels"](project)
    intake = IW["REGISTRY"]["cohort"](project, data)
    selection, geometry = IW["partition"](project, intake, labels)
    model, fits, counts = IW["learn"](selection["fit_original"], selection["fit_additional"])
    if (json.loads(json.dumps(counts)) != a["source_training_counts"] or
            fits != a["fit"] or geometry != a["geographic_checks"]):
        raise ValueError("Previous fitted cohort or three-seed fingerprints changed")
    ref = GEO["calibration_rows"].__globals__["REFERENCE"]
    prior = ref["feature_sets"]
    try:
        ref["feature_sets"] = features
        author = GEO["calibration_rows"](project, labels)
    finally:
        ref["feature_sets"] = prior
    val = {m: subset([r for r in author if r[0].endswith(m)], model, old) for m in ("CD9E", "710B")}
    ea = subset([r.features(features) for r in selection["cal"].values() if r.swath == "3"], model, old)
    if (int(ea[0].sum()), len(ea[0])) != (12, 76):
        raise ValueError("EA99 nominal reference cohort changed")
    for m, (y, base, _) in val.items():
        prior_tally = old["author_val"][m]
        current = BASE["tally"](y, base)
        if any(prior_tally[k] != current[k] for k in ("tp", "fp")):
            raise ValueError(f"Old author threshold changed in {m}")
    if BASE["tally"](ea[0], ea[1])["fp"] != old["ea99_iw3_nonships"]["fp"]:
        raise ValueError("Old EA99 negative count changed")
    locks = choose(val, ea)
    val_results = {m: summarize(*item, locks) for m, item in (val | {"EA99":ea}).items()}
    for value in val_results.values():
        for groups in value["tested"].values():
            if groups["both"]["identity_change"]["ship"]["loss"]:
                raise ValueError("Target vessel preservation was violated on calibration objects")
    sig = BASE["dump"](output / "calibration.json", {
        "physics_veto_cuts": locks, "fit": fits, "calibration": val_results,
        "protocol_sha256": sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
    })
    print(f"Physical gates locked: {sig}", flush=True)
    history_raw = (PUBLIC / "opensar_iw3_explicit_calibration/receipt.json").read_bytes()
    if sha256(history_raw).hexdigest() != "92abb0f770cd1b52e47dcc254d18ba017c132fd3c88d2b29ed0627e33a385680":
        raise ValueError("Previous held results bytes changed")
    history = json.loads(history_raw)
    held = {}
    for m in sorted(GEO["HOLD"]):
        records = [r for r in selection["held"] if r.product.endswith(m) and r.both_centers_observed and r.swath == "3"]
        held[m] = {}
        for offset in (0, 1):
            rows = [r.features(features, offset) for r in records]
            r = summarize(*subset(rows, model, old), locks)
            if r["old"] != history["held"][m][str(offset)]["author"][UNION]["IW3"]["outcome"]:
                raise ValueError("Original locked IW3 replay failed")
            held[m][str(offset)] = r
    return BASE["dump"](output / "receipt.json", {
        "calibration_sha256": sig, "held": held, "formal_scoreable_water_km2": 0,
        "object_scores_written": 0, "synthetic_specific_checks": done,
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
