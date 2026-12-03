"""Replay the same small CFAR heads at fixed Adam update checkpoints."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PRIOR = PUBLIC / "west_cfar_nonlinear_confirmed_tail"
ORIGINAL = runpy.run_path(str(PRIOR / "nonlinear.py"))
METHODS = ORIGINAL["METHODS"]
STAGES = (60, 240, 960, 3840)
LR = ORIGINAL["LR"]
PENALTY = ORIGINAL["PENALTY"]


def checkpoints(rows, known, tail, stages=STAGES):
    x = torch.as_tensor(rows, dtype=torch.float64)
    weight = torch.zeros(rows.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([weight], lr=LR)
    positives, negatives = x[known == 2], x[known == 1]
    if min(len(positives), len(negatives)) < 8:
        raise ValueError("too few verified fit labels on exactly common support")

    def loss_terms():
        p, n = positives @ weight, negatives @ weight
        costs = F.softplus(n[:, None] - p[None, :]).mean(dim=1)
        risk = ORIGINAL["pair_risk"](costs, tail) + PENALTY * weight.square().mean()
        return risk, costs

    states = {}
    for step in range(1, max(stages) + 1):
        opt.zero_grad(set_to_none=True)
        risk, _ = loss_terms()
        risk.backward()
        opt.step()
        if step in stages:
            with torch.no_grad():
                measured, costs = loss_terms()
                w = weight.numpy().copy()
                stats = dict(mean_pair_loss=float(costs.mean()), max_negative_pair_loss=float(costs.max()),
                             penalized_loss=float(measured), weight_l2=float(np.linalg.norm(w)),
                             parameter_count=len(w))
            live_loss, _ = loss_terms()
            g = float(torch.linalg.vector_norm(torch.autograd.grad(live_loss, weight)[0]))
            mu = 2.*PENALTY / len(w)
            states[step] = (w, stats, dict(grad_l2=g, strong_convexity_floor=mu,
                                          training_gap_upper_bound=g*g/(2.*mu)))
    return states


def fit(r, data, project):
    day = r.wind["EARLY"][1]
    x, y, training = ORIGINAL["known_pool"](r, data, project, day)
    wrong, swaps = ORIGINAL["mismatch"](day, x)
    scale = ORIGINAL["fit_scale"](x)
    known = y > 0
    training["swapped_input_rows"] = swaps
    base_maps = {"os": ORIGINAL["empirical_map"](x[:, 2], x[:, 0]),
                 "joshi_k": ORIGINAL["empirical_map"](x[:, 4], x[:, 0])}
    stage_data = {step: (scale, {}, dict(base_maps), {}) for step in STAGES}
    diagnostics = {step: {} for step in STAGES}
    for name in METHODS[3:]:
        used = wrong if name == "scrambled_tail" else x
        z = ORIGINAL["design"](used, scale, linear=name == "linear_pair")
        states = checkpoints(z[known], y[known], tail=name.endswith("_tail"))
        for step, (param, stats, diagnostics_at_step) in states.items():
            _, weights, maps, fits = stage_data[step]
            weights[name] = param
            maps[name] = ORIGINAL["empirical_map"](z @ param, x[:, 0])
            fits[name] = stats
            diagnostics[step][name] = {**diagnostics_at_step,
                "param_l2_distance_from_240": float(np.linalg.norm(param-states[240][0]))}
    model = {}
    for step, (a, weights, maps, stats) in stage_data.items():
        training_at_step = {**training, "objective_checks": stats, "score_axis_count": x.shape[1],
            "training_weight_sha256": {name:sha256(w.tobytes()).hexdigest() for name, w in weights.items()}}
        model[step] = (a, weights, maps, training_at_step)
    return model, diagnostics


def compact_point(p):
    if p is None:
        return None
    return {k:p[k] for k in ("tp", "fp", "precision", "recall", "breakdown", "accepted")}


def compact_scope(x):
    counts = {}
    for name, values in x["results"].items():
        counts[name] = {k: (v if k == "condition_ap" else compact_point(v)) for k, v in values.items()}
    return {**x, "results":counts}


def scalar_drifts(actual, expected, path=()):
    if isinstance(expected, dict):
        assert set(actual) == set(expected), path
        return [d for k in expected for d in scalar_drifts(actual[k], expected[k], (*path, k))]
    if actual == expected:
        return []
    if isinstance(expected, float) and isinstance(actual, (float, int)):
        if np.isclose(actual, expected, atol=1e-13, rtol=1e-13):
            return [(".".join(path), abs(actual-expected))]
    raise AssertionError((path, actual, expected))


def run(project,data,out,reuse=False):
    sys.path[:0] = [str(project/p) for p in ("tools_local","power_rd_projection","")]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert ORIGINAL["STEPS"] == 240 and LR == .025
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    models, diagnostics = fit(r,data,project)
    historical_lock = json.loads((PRIOR/"lock.json").read_bytes())
    historical_results = json.loads((PRIOR/"results.json").read_bytes())
    assert models[240][3] == historical_lock["training"]
    print("Recovered 240-step weights and fit diagnostics exactly", flush=True)

    def stage(day, scopes, early):
        # Cache only measured original support in this process. Restore the reader
        # before another day is evaluated. Receipts get copied per checkpoint.
        cfar = ORIGINAL["cfar"]
        initial_prepare = cfar.prepare
        packed, receipt = initial_prepare(r,data,day,scopes)
        frames, receipts = {}, {}
        try:
            cfar.prepare = lambda _r,_data,_day,_scopes:(packed,deepcopy(receipt))
            for step, params in models.items():
                views, receipts[step] = ORIGINAL["score_views"](r,data,day,scopes,params[:3])
                frames[step] = {scope:ORIGINAL["attach"](r,data,project,day,scope,view,early)
                                for scope,view in views.items()}
        finally:
            cfar.prepare = initial_prepare
        return frames, receipts

    early = {day:stage(day,("full",),True) for day in r.wind["EARLY"]}
    locks = {step:ORIGINAL["build_lock"](r,{day:v[0][step]["full"] for day,v in early.items()},m[3],
             {day:v[1][step] for day,v in early.items()}) for step,m in models.items()}
    assert json.loads(json.dumps(locks[240])) == historical_lock
    locked = {"protocol_sha256":ORIGINAL["digest"](HERE/"PROTOCOL_ZH.md"),"updates":list(STAGES),
              "lr":LR,"training_only_geometry_overlap_with_calibration":False,
              "independent_late_reference_read_before_lock":False,"formal_confirmation_scored":False,
              "exact_old_fit_and_july_policy_at_240":True,"diagnostics":diagnostics,"policies":locks}
    if reuse:
        assert json.loads((out/"lock.json").read_bytes())==json.loads(json.dumps(locked))
    else:
        r.engine.save(out/"lock.json",locked)
    print("All four July policies locked before measuring late references", flush=True)
    late = {day:stage(day,tuple(r.engine.SCOPES),False) for day in r.wind["LATE"]}
    tables = {}
    drifts = []
    for step, lock in locks.items():
        values={scope:ORIGINAL["evaluate_scope"](r,{d:v[0][step][scope] for d,v in late.items()},lock,n,area)
                for scope,(area,n) in r.engine.SCOPES.items()}
        if step==240:
            drifts=scalar_drifts(json.loads(json.dumps(values)),historical_results["scopes"])
            if drifts:
                print("240-step aggregate floating-point drifts only",len(drifts),max(v for _,v in drifts),flush=True)
            assert {d:v[1][step] for d,v in late.items()}==historical_results["measurement"]
        orig = values["full"]["results"]["original"]["whole_veto"]
        assert (orig["tp"],orig["fp"])==(136,631)
        tables[step]={scope:compact_scope(v) for scope,v in values.items()}
    r.engine.save(out/"results.json", {"lock_sha256":ORIGINAL["digest"](out/"lock.json"),
        "old_240_late_aggregate_byte_values_exact":not drifts,"old_240_late_rounding_drift":dict(
            item_count=len(drifts),max_abs=max((v for _,v in drifts),default=0.),example_paths=[k for k,_ in drifts[:6]]),
        "formal_confirmation_scored":False,
        "whole_parameters_selected_early":True,"per_candidate_scores_saved":False,
        "scopes_by_updates":tables})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project",type=Path)
    cli.add_argument("data",type=Path)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--verify",action="store_true")
    mode.add_argument("--complete",action="store_true")
    a=cli.parse_args()
    if a.verify:
        with TemporaryDirectory(prefix="west_cfar_duration_verify_") as tmp:
            folder=Path(tmp)
            run(a.project,a.data,folder)
            names=("lock.json","results.json")
            assert all((folder/n).read_bytes()==(HERE/n).read_bytes() for n in names)
        (HERE/"verification.json").write_text(json.dumps(
            {"byte_exact":{n:ORIGINAL["digest"](HERE/n) for n in names},"old_240_lock_and_late_counts_match":True,
             "formal_confirmation_scored":False},indent=2)+"\n",encoding="utf-8")
    elif a.complete:
        assert (HERE/"lock.json").exists() and not (HERE/"results.json").exists()
        run(a.project,a.data,HERE,reuse=True)
    else:
        assert not (HERE/"lock.json").exists()
        run(a.project,a.data,HERE)

