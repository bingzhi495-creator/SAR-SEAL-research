"""Compare equally sized bounded heads with measured nested-aperture features."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch
from torch.nn import functional as F

from features import HERE, WIDTH_ARMS, model

EARLY_WITH_RAW = "20200724"


def design(calls, features, arm, widths=WIDTH_ARMS):
    spec = (np.zeros((len(calls), 4), dtype="f4") if arm == "scalar"
            else features[:, widths.index(arm)])
    return np.column_stack((calls[:, 0], spec)).astype("f4")


def labeled_rows(data, folder=HERE):
    anchors, labels, weak, _ = model.prior.samples(EARLY_WITH_RAW, data)
    date = EARLY_WITH_RAW
    with (
        np.load(data / "peak_aligned_identity" / f"{date}_blind.npz") as old,
        np.load(data / folder.name / f"{date}_features.npz") as views,
    ):
        baseline = views["train_calls"]
        np.testing.assert_array_equal(baseline, old["calls"])
        x = old["features"][:, :24].astype("f8")
        lookup = {v.tobytes(): i for i, v in enumerate(x)}
        assert len(lookup) == len(x)
        rows = np.array([lookup[r.tobytes()] for r in np.vstack((anchors, weak["random"]))])
        roles = np.r_[labels.astype(int), np.full(len(weak["random"]), 2)]
        admissible = views["train_measured"][rows]
        keep = rows[admissible]
        return baseline[keep], views["train_features"][keep], roles[admissible], Counter(roles.tolist())


def fit(data, folder=HERE, widths=WIDTH_ARMS):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    calls, feat, y, initial_roles = labeled_rows(data, folder)
    cutoff = model.prior.get(HERE.parent / "dense_polar_channels" / "thresholds.json")[
        "locks"]["aligned"]["cal_recall80"]
    scores = torch.from_numpy(calls[:, 0].astype("f4"))
    role = torch.from_numpy(y)
    selected = scores >= cutoff
    boats = (role == 1) & selected
    nonships = (role == 0) & selected
    assert boats.any() and nonships.any()
    buffer = torch.minimum((scores[boats]-cutoff)/2, torch.full_like(scores[boats], .1))

    def protected_loss(score, unused_roles, unused_method, unused_pairs):
        keep = F.softplus((cutoff + buffer - score[boats]) / .15).mean()
        reject = F.softplus((score[nonships] - cutoff + .10) / .15).mean()
        return (8 * keep + reject) / 9

    saved, report = {}, {}
    for name in ("scalar", *widths):
        raw = design(calls, feat, name, widths)
        center = raw.mean(axis=0)
        scale = np.maximum(raw.std(axis=0), .1)
        x = torch.from_numpy(model.standardize(raw, center, scale))
        saved[name+"_mean"] = center
        saved[name+"_scale"] = scale
        report[name] = {}
        for seed in model.SEEDS:
            arrays, diagnostics = model.fit(x, scores, role, name, None, seed, primary=protected_loss)
            saved.update({f"{name}_{seed}_{k}": v for k, v in arrays.items()})
            report[name][str(seed)] = diagnostics
    np.savez(data / folder.name / "weights.npz", **saved)
    model.prior.put("training.json", dict(source_date=EARLY_WITH_RAW, original_roles=initial_roles,
        trained_roles=Counter(y.tolist()), active_boats=int(boats.sum()), active_nonships=int(nonships.sum()),
        reference_threshold=cutoff, seeds=model.SEEDS, updates=model.UPDATES, architectures=report))


def freeze_variant(calls, x, use, param, name):
    view = model.standardize(x[use], param[name+"_mean"], param[name+"_scale"])
    delta = np.mean([model.MAX_PENALTY * expit(model.predict(view, param, name, seed))
                     for seed in model.SEEDS], axis=0)
    score = calls[:, 0].copy()
    score[use] -= delta
    assert np.all(score <= calls[:, 0])
    np.testing.assert_array_equal(score[~use], calls[~use, 0])
    order = np.argsort(-score, kind="stable")
    out = np.column_stack((score[order], calls[order, 1:]))
    np.testing.assert_array_equal(out[np.argsort(order), 1:], calls[:, 1:])
    return out


def replay(data, day, folder=HERE, widths=WIDTH_ARMS, nominal_arm="real256"):
    cache = data / folder.name
    arms = ("scalar", *widths)
    sensitivity = nominal_arm + "_nominal"
    scopes = ("full",) if day in model.prior.EARLY else ("full", "sub")
    diagnostics = {}
    for scope in scopes:
        base = model.original(day, data, scope)
        outputs = {"ordinary": base}
        if day == "20200719":
            outputs.update({name: base for name in (*arms, sensitivity)})
            diagnostics[scope] = dict(measured=0, fallback=len(base), chosen_crop_nominal=0)
        else:
            with (
                np.load(cache / f"{day}_features.npz", allow_pickle=False) as f,
                np.load(cache / "weights.npz", allow_pickle=False) as param,
            ):
                np.testing.assert_array_equal(f[scope+"_calls"], base)
                use, nominal = f[scope+"_measured"], f[scope+"_nominal"]
                feat = f[scope+"_features"]
                assert np.all(use >= nominal)
                for arm in arms:
                    x = design(base, feat, arm, widths)
                    outputs[arm] = freeze_variant(base, x, use, param, arm)
                x = design(base, feat, nominal_arm, widths)
                outputs[sensitivity] = freeze_variant(base, x, nominal, param, nominal_arm)
            diagnostics[scope] = dict(measured=int(use.sum()), fallback=int((~use).sum()),
                                      chosen_crop_nominal=int(nominal.sum()))
        appendix = "_sub" if scope == "sub" else ""
        np.savez_compressed(cache / f"{day}{appendix}_calls.npz", **outputs)
    older = model.prior.get(HERE.parent / "candidate_background_control" / f"scan_{day}.json")
    model.prior.put(f"scan_{day}.json", dict(older, same_width_support=diagnostics))


def run(stage, data, folder=HERE, widths=WIDTH_ARMS, nominal_arm="real256"):
    model.SCORE.HERE = model.prior.HERE = folder
    if stage == "calibrate":
        fit(data, folder, widths)
        for day in model.prior.EARLY:
            replay(data, day, folder, widths, nominal_arm)
        model.SCORE.calibrate(data)
    else:
        lock = folder / "thresholds.json"
        original_hash = hashlib.sha256(lock.read_bytes()).hexdigest()
        assert model.prior.get(lock)["ships"] == 88
        for day in model.prior.LATER:
            replay(data, day, folder, widths, nominal_arm)
        model.SCORE.evaluate(data)
        assert hashlib.sha256(lock.read_bytes()).hexdigest() == original_hash
        new = model.prior.get(folder / "pooled.json")
        old = model.prior.get(HERE.parent / "rd_low_false_rank" / "pooled.json")
        assert all(new[k]["models"]["ordinary"] == v["models"]["ordinary"] for k, v in old.items())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("calibrate", "evaluate"))
    cli.add_argument("data", type=Path)
    args = cli.parse_args()
    run(args.stage, args.data)
