"""Calibrate local RD contrasts within the original candidate score strata."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
EARLY = ("20200719", "20200724")
LATE = ("20200824", "20200910")
ARMS = ("pooled_global", "pooled_conditional", "scene_global", "scene_conditional", "wrong_bucket")
WIDTHS = (0., .25, .5, 1.)
EDGES = np.asarray([-3.55, -3.2, -2.85, -2.45, -2.05, -1.65, -1.2])


@dataclass(frozen=True)
class Matrix:
    calls: np.ndarray
    fields: np.ndarray
    valid: np.ndarray


def fitted_stats(score, features, valid):
    def robust(values):
        q1, median, q3 = np.quantile(values, [.25, .5, .75], axis=0)
        return np.stack([median, np.maximum(q3 - q1, .25)])

    global_stats = robust(features[valid])
    bins = np.searchsorted(EDGES, score, side="right")
    summary, sizes = [], []
    for b in range(len(EDGES) + 1):
        observed = features[valid & (bins == b)]
        sizes.append(len(observed))
        summary.append(robust(observed) if len(observed) >= 32 else global_stats)
    return global_stats, np.asarray(summary), sizes


def normalized(score, features, table, role):
    global_stats, stats, _ = table
    if role == "global":
        center, spread = global_stats
    else:
        bins = np.searchsorted(EDGES, score, side="right")
        if role == "wrong_bucket":
            bins = bins ^ 1
        center, spread = stats[bins].transpose(1, 0, 2)
    return np.tanh((features - center) / spread)


def load_matrix(engine, data, project, day, scope):
    with np.load(engine.audit.ordinary(data / "rd_local_scale_rank" / f"{day}_features.npz"),
                 allow_pickle=False) as content:
        m = Matrix(*(content[f"{scope}_{key}"] for key in ("calls", "features", "valid")))
    expected = (engine.open_bank(data, project, day, scope).calls if scope == "train"
                else engine.original(data, day, scope))
    np.testing.assert_array_equal(expected, m.calls)
    assert m.fields.shape == (len(m.calls), 10) and m.valid.dtype == bool and np.isfinite(m.fields).all()
    return m


def describe(m):
    return fitted_stats(m.calls[:, 0], m.fields[:, 2:], m.valid)


def designs(m, scene, pooled):
    calibration = (pooled, pooled, scene, scene, scene)
    modes = ("global", "conditional", "global", "conditional", "wrong_bucket")
    cover = 2. * m.fields[:, :2] - 1.
    return {key: np.column_stack((cover, normalized(m.calls[:, 0], m.fields[:, 2:], table, mode)))
            for key, table, mode in zip(ARMS, calibration, modes, strict=True)}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fit(engine, project, data):
    train = {day: load_matrix(engine, data, project, day, "train") for day in EARLY}
    pool = Matrix(*(np.concatenate([getattr(m, name) for m in train.values()])
                    for name in ("calls", "fields", "valid")))
    stats = {d: describe(m) for d, m in train.items()}
    pooled = describe(pool)
    observations = {}
    notes = {}
    for day, m in train.items():
        ids, role, _ = engine.labelled(data, project, day, m.calls)
        keep = m.valid[ids] & (role != 0)
        labels = role[keep] == 2
        x = {a: v[ids[keep]] for a, v in designs(m, stats[day], pooled).items()}
        observations[day] = labels, x
        notes[day] = {"ships": int(labels.sum()), "explicit_nonships": int((~labels).sum()),
                      "unlabeled_support_by_bin": stats[day][2]}
    y = np.concatenate([lab for lab, _ in observations.values()])
    models = {}
    receipts = {}
    for arm in ARMS:
        rows = np.vstack([x[arm] for _, x in observations.values()])
        model = LogisticRegression(C=1., class_weight="balanced", solver="lbfgs",
                                   max_iter=200, tol=1e-8).fit(rows, y)
        weights = np.r_[model.intercept_, model.coef_[0]].astype("<f8")
        models[arm] = model
        receipts[arm] = {"iterations": int(model.n_iter_[0]), "parameters": len(weights),
                         "coefficient_sha256": sha256(weights.tobytes()).hexdigest()}
    return models, stats, pooled, train, {"early_training": notes, "pooled_by_bin": pooled[2], "fitted": receipts}


def make_frame(r, cfar, data, project, day, scope, matrix, scene, pooled, models):
    features = designs(matrix, scene, pooled)
    score = {}
    for arm, values in features.items():
        output = np.full(len(matrix.calls), np.nan)
        output[matrix.valid] = models[arm].decision_function(values[matrix.valid])
        score[arm] = output
    g, _, _ = cfar.attach(r, data, project, day, scope, (matrix.calls, matrix.calls, None), day in EARLY)
    return g, matrix, score


def rank(r, frames, arm, width):
    marked = {}
    for day, (graph, m, scores) in frames.items():
        calls = m.calls.copy()
        if width:
            calls[m.valid, 0] += width * np.tanh(scores[arm][m.valid])
        marked[day] = graph.mark(calls)
    return r.engine.rank_inputs(marked)


def freeze(r, cfar, frames):
    api = r.engine.earlier_score
    ships, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    base = api.snapshot(rank(r, frames, "original", 0.), r.CUT, ships, area)
    target = {d: base["days"][d]["tp"] for d in EARLY}
    assert tuple(target.values()) == (22, 49)
    arms = {}
    for arm in ("original", *ARMS):
        cases = []
        for w in (0.,) if arm == "original" else WIDTHS:
            rows = rank(r, frames, arm, w)
            high = min(cfar.prefix_metrics({d: rows[d]}, n)[1] for d, n in target.items())
            strict = api.summarize(rows, ships, area)["area_precision90"]
            cases.append({"width": w, "high": api.snapshot(rows, high, ships, area),
                          "strict": api.snapshot(rows, strict, ships, area)})
        high = min(cases, key=lambda x: (x["high"]["fp"], x["width"]))
        strict = min((k for k in cases if k["strict"] is not None),
                     key=lambda x: (-x["strict"]["tp"], x["strict"]["fp"], x["width"]), default=None)
        arms[arm] = {"high": {"width": high["width"], "point": high["high"]},
                     "strict": None if strict is None else {"width": strict["width"], "point": strict["strict"]}}
    return {"per_day_target": target, "arms": arms, "formal_confirmation_scored": False,
            "late_references_used_to_lock": False}


def known_rank(r, frames):
    out = {}
    for day, (graph, m, scores) in frames.items():
        use = m.calls[:, 0] >= r.CUT
        tags = [(role == "tp", j) for _, role, _, j in graph.mark(m.calls[use])
                if role in ("tp", "explicit_nonship") and m.valid[j]]
        y, ids = (np.asarray(v) for v in zip(*tags))
        known_scores = {"original": m.calls[ids, 0], **{a: value[ids] for a, value in scores.items()}}
        out[day] = {"supported_ships": int(y.sum()), "supported_explicit_nonship": int((~y).sum()),
                    "auc_supported": {a: float(roc_auc_score(y, z)) if np.unique(y).size == 2 else None
                                      for a, z in known_scores.items()}}
    return out


def evaluate(r, cfar, frames, lock, ships, area):
    api = r.engine.earlier_score
    methods = {}
    for arm, selected in lock["arms"].items():
        w = 0. if arm == "original" else .5
        points = {**selected, "fixed_half": {"width": w, "point": {"threshold": r.CUT}},
                  "fixed_one": {"width": 2*w, "point": {"threshold": r.CUT}}}
        methods[arm] = {}
        for name, s in points.items():
            if s is None:
                continue
            rows = rank(r, frames, arm, s["width"])
            _, same = cfar.prefix_metrics(rows, ceil(.8*ships))
            strict = api.summarize(rows, ships, area)["area_precision90"]
            methods[arm][name] = {
                "width": s["width"], "point": api.snapshot(rows, s["point"]["threshold"], ships, area),
                "same80": api.snapshot(rows, same, ships, area), "area_with_precision90": api.snapshot(rows, strict, ships, area)}
    return methods


def run(project, data, out):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / s) for s in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    models, stats, pooled, train, fit_receipt = fit(r.engine, project, data)
    early = {}
    for day in EARLY:
        m = load_matrix(r.engine, data, project, day, "full")
        fit_pos = set(map(tuple, train[day].calls[:, 1:]))
        assert fit_pos.isdisjoint(map(tuple, m.calls[:, 1:]))
        early[day] = make_frame(r, cfar, data, project, day, "full", m, stats[day], pooled, models)
    lock = freeze(r, cfar, early)
    lock["training"] = fit_receipt
    lock["protocol_sha256"] = digest(HERE / "PROTOCOL_ZH.md")
    lockpath = out / "lock.json"
    r.engine.save(lockpath, lock)
    print("Frozen July thresholds.", flush=True)

    # Target statistics use full candidate arrays only. Candidate references are joined later.
    full = {d: load_matrix(r.engine, data, project, d, "full") for d in LATE}
    target_stats = {d: describe(m) for d, m in full.items()}
    report = {}
    for scope, (area, ships) in r.engine.SCOPES.items():
        target = full if scope == "full" else {d: load_matrix(r.engine, data, project, d, scope) for d in LATE}
        late = {d: make_frame(r, cfar, data, project, d, scope, m, target_stats[d], pooled, models)
                for d, m in target.items()}
        methods = evaluate(r, cfar, late, lock, ships, area)
        report[scope] = {"methods": methods, "known_high": known_rank(r, late), "area_km2": area,
                         "reference_ships": ships, "restrict_uses_full_statistics": scope == "sub",
                         "support": {d: {"candidates": len(m.calls), "valid": int(m.valid.sum())}
                                     for d, m in target.items()}}
    old = report["full"]["methods"]["original"]["high"]
    assert (old["point"]["tp"], old["point"]["fp"], old["same80"]["fp"]) == (136, 631, 370)
    r.engine.save(out / "results.json", {"scopes": report, "lock_sha256": digest(lockpath),
                                        "target_unlabeled_support_by_bin": {d: target_stats[d][2] for d in LATE},
                                        "formal_confirmation_scored": False})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.verify:
        with TemporaryDirectory(prefix="verify_rd_condition_") as directory:
            out = Path(directory)
            run(args.project, args.data, out)
            names = ("lock.json", "results.json")
            assert all((out / n).read_bytes() == (HERE / n).read_bytes() for n in names)
        (HERE / "verification.json").write_text(json.dumps({
            "byte_exact": {n: digest(HERE/n) for n in names},
            "formal_confirmation_scored": False}, indent=2) + "\n", encoding="utf-8")
    else:
        assert not (HERE / "lock.json").exists()
        run(args.project, args.data, HERE)
