"""Recover near/far RD clutter spread from saved blinded scalar features."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import ceil, floor
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ("20200719", "20200724", "20200824", "20200910")
ARMS = ("original", "score_and_coverage", "target_contrast", "shuffled_619", "shuffled_907", "ring_spread")
EXTRAS = ("explicit_nonship", "unmatched", "duplicate")
MIN_CELLS = 24
MIN_DIFFERENCE = .02
SEEDS = (619, 907)


def ring_features(raw):
    near = raw[:, 2:6].reshape(-1, 2, 2)
    far = raw[:, 6:10].reshape(-1, 2, 2)
    dn, df = near[..., 0] - near[..., 1], far[..., 0] - far[..., 1]
    support = (raw[:, 0] * 148 >= MIN_CELLS - 1e-8) & (raw[:, 1] * 600 >= MIN_CELLS - 1e-8)
    support &= ((dn * df > 0) & (np.abs(dn) >= MIN_DIFFERENCE) & (np.abs(df) >= MIN_DIFFERENCE)).all(axis=1)
    spread = np.zeros_like(dn)
    spread[support] = np.log(dn[support] / df[support])
    return support, (dn + df) / 2, spread


def donors(scores, coverage, support, seed):
    rng = np.random.default_rng(seed)
    donor = np.full(len(scores), -1, dtype=int)
    candidates = np.flatnonzero(support)
    score_bin = np.floor(scores * 2).astype(int)
    cover_bin = np.minimum(np.floor(coverage * 4), 3).astype(int)
    stratum = np.column_stack((score_bin, cover_bin))

    def rotate(groups):
        for group in np.unique(groups[candidates], axis=0):
            match = (groups[candidates] == group).all(axis=1)
            rows = candidates[match & (donor[candidates] < 0)]
            if len(rows) > 1:
                ordered = rng.permutation(rows)
                donor[ordered] = np.roll(ordered, 1)

    rotate(stratum)
    rotate(stratum[:, :1])
    rotate(np.zeros((len(scores), 1), dtype=int))
    assigned = np.flatnonzero(donor >= 0)
    assert np.all(donor[assigned] != assigned)
    assert np.all(support[donor[assigned]])
    assert np.array_equal(np.sort(donor[assigned]), assigned)
    return donor


def selfcheck():
    mu_near, mu_far = np.array([4., .5]), np.array([7., 2.])
    near_sigma, far_sigma = np.array([.5, 1.2]), np.array([1., .4])
    center = np.array([[3., 2.], [10., 4.], [2., 4.]])
    patch = np.array([[2., 6.], [6., 1.], [2., 4.]])
    vals = np.stack((center, patch), axis=2)
    near = (vals - mu_near[None,:,None]) / near_sigma[None,:,None]
    far = (vals - mu_far[None,:,None]) / far_sigma[None,:,None]
    raw = np.column_stack((np.ones((3, 2)), near.reshape(-1, 4), far.reshape(-1, 4)))
    support, _, spread = ring_features(raw)
    assert support.tolist() == [True, True, False]
    np.testing.assert_allclose(spread[support], np.tile(np.log(far_sigma/near_sigma), (2,1)), atol=1e-14)
    flip = raw.copy()
    flip[0, 0] = .1
    flip[1, 6:8] = flip[1, 6:8][::-1]
    assert not ring_features(flip)[0].any()
    donor = donors(np.arange(8), np.ones((8, 2)), np.ones(8, dtype=bool), 12)
    assert sorted(donor.tolist()) == list(range(8))
    c = np.indices((33,33)) - 16
    d = np.square(c).sum(axis=0)
    assert [int(((d > lo**2) & (d <= hi**2)).sum()) for lo,hi in ((4,8),(8,16))] == [148,600]
    return {"known_ring_spread_ratio": np.exp(spread[0]).tolist(),
            "no_data_and_sign_controls_verified": True}


def measure(r, data, day, scope, calls):
    path = r.engine.audit.ordinary(data/"rd_local_scale_rank"/f"{day}_features.npz")
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(calls, z[f"{scope}_calls"])
        raw = z[f"{scope}_features"]
        standard = z[f"{scope}_valid"]
    assert raw.shape == (len(calls), 10)
    assert np.isfinite(raw).all()
    support, target, spread = ring_features(raw)
    coverage = raw[:, :2]
    donor = [donors(calls[:, 0], coverage, support, seed) for seed in SEEDS]
    use = support & (donor[0] >= 0) & (donor[1] >= 0)
    for index in donor:
        assert np.array_equal(index[use] >= 0, np.ones(len(index[use]), dtype=bool))
    design = np.column_stack((calls[:, 0], coverage))
    variants = (target, spread[donor[0]], spread[donor[1]], spread)
    return design, variants, use, standard


def model_aux(base, y, x):
    weight = np.where(y, y.size/(2*y.sum()), y.size/(2*(~y).sum()))
    def loss(w):
        z = base + x @ w
        return (np.sum(weight * (np.logaddexp(0, z) - y*z)) + .5*np.square(w).sum(),
                x.T @ (weight * (expit(z)-y)) + w)
    result = minimize(loss, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True,
                      options={"maxiter": 300, "gtol": 1e-8})
    assert result.success
    return result.x, int(result.nit)


def scale_aux(v, support, scale):
    x = np.zeros_like(v)
    x[support] = np.clip(scale.transform(v[support]), -5, 5)
    return x


def fit(r, project, data):
    fits, report = [], {}
    for day in DAYS[:2]:
        bank = r.engine.open_bank(data, project, day, "train")
        cal = r.engine.original(data, day, "full")
        assert not set(map(tuple, bank.calls[:, 1:])).intersection(map(tuple, cal[:, 1:]))
        ids, roles, _ = r.engine.labelled(data, project, day, bank.calls)
        main, variants, use, _ = measure(r, data, day, "train", bank.calls)
        known = roles > 0
        ix, y = ids[known], roles[known] == 2
        fits.append((main[ix], np.stack([v[ix] for v in variants]), use[ix], y))
        report[day] = {"known_ship": int(y.sum()), "explicit_nonship": int((~y).sum()),
                       "extra_supported_ship": int((y & use[ix]).sum()),
                       "extra_supported_nonship": int((~y & use[ix]).sum()),
                       "train_calibration_positions_overlapping": 0}
    x = np.vstack([f[0] for f in fits])
    variants = np.concatenate([f[1] for f in fits], axis=1)
    use, y = [np.concatenate([row[i] for row in fits]) for i in (2,3)]
    scale = StandardScaler().fit(x)
    base = LogisticRegression(C=1., class_weight="balanced", max_iter=300, tol=1e-8)
    base.fit(scale.transform(x), y)
    assert base.n_iter_[0] < base.max_iter
    logit = base.decision_function(scale.transform(x))
    report["score_and_coverage"] = {"parameters": 4, "iterations": int(base.n_iter_[0])}
    arms = []
    for name, v in zip(ARMS[2:], variants, strict=True):
        aux_scale = StandardScaler().fit(v[use])
        coefficient, iterations = model_aux(logit, y, scale_aux(v, use, aux_scale))
        report[name] = {"shared_parameters": 4, "extra_parameters": 2, "iterations": iterations}
        arms.append((aux_scale, coefficient))
    return scale, base, arms, report


def frame(r, cfar, project, data, day, models):
    calls = r.engine.original(data, day, "full")
    main, variants, use, old_coverage = measure(r, data, day, "full", calls)
    scale, base, arms, _ = models
    logit = base.decision_function(scale.transform(main))
    z = np.column_stack((calls[:, 0], logit, *[logit + scale_aux(v,use,s) @ w
                            for (s,w),v in zip(arms,variants,strict=True)]))
    assert np.isfinite(z).all()
    for i in range(2, len(ARMS)):
        np.testing.assert_array_equal(z[~use,i],logit[~use])
    graph, _, _ = cfar.attach(r, data, project, day, "full", (calls, calls, None), day in DAYS[:2])
    marked = {}
    for i, name in enumerate(ARMS):
        scored = calls.copy().astype(float)
        scored[:, 0] = z[:,i]
        marked[name] = graph.mark(scored)
    high = calls[:, 0] >= r.CUT
    # Original score defines these groups; reassociation follows each arm below.
    original_roles = {i: role for _,role,_,i in marked["original"]}
    index = [graph.order[tuple(row[1:])] for row in calls[high]]
    roles = np.array([original_roles[ix] for ix in index])
    coverage = {}
    for role in np.unique(roles):
        eligible = roles == role
        coverage[role] = {"total": int(eligible.sum()), "spread_supported": int((eligible & use[high]).sum())}
    print(day, len(calls), int(use.sum()), int(high.sum()), int((high & use).sum()), flush=True)
    return graph, marked, {"rows": len(calls), "learned_fallback_or_readout": len(calls),
                           "physical_readout": int(use.sum()), "original_scale_mask": int(old_coverage.sum()),
                           "high_by_role": coverage}


def transfer_curves(frames, evaluator, n, area):
    graph = {day:item[0] for day,item in frames.items()}
    by_arm = {arm:{day: item[1][arm] for day,item in frames.items()} for arm in ARMS}
    cuts = {arm:evaluator.curve(v, floor(area/1000), ceil(.8*n)) for arm,v in by_arm.items()}
    return graph, by_arm, cuts


def metrics(evaluator, marks, graph, cut, n, area):
    point, selected = evaluator.snapshot(marks, graph, cut)
    point["recall"] = point["tp"]/n
    point["precision"] = point["tp"] / (point["tp"]+point["fp"]) if point["tp"]+point["fp"] else None
    point["fp_per_1000_km2"] = point["fp"] * 1000 / area
    point["meets_engineering_goal"] = (
        point["tp"] >= ceil(.8*n) and point["fp"] <= floor(area/1000)
        and point["precision"] is not None and point["precision"] >= .9)
    return point, selected


def save(path, body):
    path.write_text(json.dumps(body, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(project, data, output):
    check = selfcheck()
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/s) for s in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_joshi_rd_cfar_baseline/cfar.py")))
    evaluation = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_budget_recovery/replay.py")))
    models = fit(r, project, data)
    early = {day:frame(r,cfar,project,data,day,models) for day in DAYS[:2]}
    early_n, early_area = r.engine.EXPECTED_TRAIN_AND_LOCK
    early_graph, early_marks, early_cuts = transfer_curves(early, evaluation, early_n, early_area)
    expected = metrics(evaluation, early_marks["original"], early_graph, r.CUT, early_n, early_area)[0]
    assert expected["tp"] == 71
    lock = {"protocol_sha256": sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
            "calibration_references": early_n, "calibration_area_km2": early_area, "fit": models[3],
            "selfcheck": check, "thresholds": early_cuts, "original_threshold_crosscheck": expected,
            "support": {day: frame[2] for day,frame in early.items()},
            "late_labels_or_features_read_before_lock": False, "formal_confirmation_scored": False}
    save(output/"lock.json", lock)
    print("July lock saved",flush=True)

    late = {day:frame(r,cfar,project,data,day,models) for day in DAYS[2:]}
    area, n = r.engine.SCOPES["full"]
    graph, by_arm, late_cuts = transfer_curves(late,evaluation,n,area)
    assert sum(len(g.ship_ids) for g in graph.values()) == n == 165
    base, base_selected = metrics(evaluation, by_arm["original"], graph, r.CUT, n, area)
    assert (base["tp"],base["fp"]) == (136,631)
    out = {}
    for arm in ARMS:
        marks = by_arm[arm]
        points = {}
        for label, cutoff in (
                ("july_high_recall", early_cuts[arm]["at_target"]),
                ("july_strict", early_cuts[arm]["area_precision90"]),
                ("late_same_recall_diagnostic", late_cuts[arm]["at_target"]),
                ("late_strict_diagnostic", late_cuts[arm]["area_precision90"])):
            point, choose = metrics(evaluation,marks,graph,cutoff,n,area)
            point["against_original_high"] = evaluation.turnover(base_selected,choose,graph)
            points[label] = point
        points["known_original_high_auroc"] = {}
        for day in DAYS[2:]:
            base_cut = [row for row in by_arm["original"][day] if row[0] >= r.CUT and row[1] in ("tp","explicit_nonship")]
            score = {i: s for s,_,_,i in marks[day]}
            points["known_original_high_auroc"][day] = float(roc_auc_score(
                [role=="tp" for _,role,_,_ in base_cut], [score[ix] for *_,ix in base_cut]))
        out[arm] = points
    save(output/"results.json", {"area_km2":area,"reference_ships":n,"original_high":base,
         "late_input_support":{day: row[2] for day,row in late.items()},"arms":out,
         "lock_sha256":sha256((output/"lock.json").read_bytes()).hexdigest(),
         "formal_confirmation_scored": False})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", nargs="?", type=Path)
    cli.add_argument("data", nargs="?", type=Path)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--selfcheck", action="store_true")
    args = cli.parse_args()
    if args.selfcheck:
        print(selfcheck())
    elif args.verify:
        names = ("lock.json","results.json")
        with TemporaryDirectory(prefix="west_ring_spread_verify_") as tmp:
            run(args.project,args.data,Path(tmp))
            assert all((HERE/name).read_bytes()==(Path(tmp)/name).read_bytes() for name in names)
        save(HERE/"verification.json", {"byte_exact_sha256": {name:sha256((HERE/name).read_bytes()).hexdigest()
                  for name in names}})
    else:
        assert args.project and args.data and not (HERE/"lock.json").exists()
        run(args.project,args.data,HERE)

