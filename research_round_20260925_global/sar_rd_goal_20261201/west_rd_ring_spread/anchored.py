"""Post-failure sensitivity with a fixed signed bound on original RD logit residual."""

import argparse
from hashlib import sha256
import math
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from spread import (DAYS, HERE, PUBLIC, fit, measure, metrics, save, scale_aux, selfcheck)


ARMS = ("original", "score_only", "score_and_coverage", "target_contrast",
        "shuffled_619", "shuffled_907", "ring_spread")
AMPLITUDES = (.25, .5)
TOLERANCE = (0, 1)


def input_frame(r, cfar, project, data, day, models):
    calls = r.engine.original(data, day, "full")
    main, variants, use, _ = measure(r, data, day, "full", calls)
    scale, head, arms, _ = models
    cover = scale.transform(main)[:,1:] @ head.coef_[0,1:]
    signal = {arm:cover + scale_aux(v,use,s) @ w
              for arm, (s,w), v in zip(ARMS[3:],arms,variants,strict=True)}
    signal["score_and_coverage"] = cover
    signal["score_only"] = calls[:,0]
    graph,_,_ = cfar.attach(r,data,project,day,"full",(calls,calls,None),day in DAYS[:2])
    return graph,calls,use,signal


def original(graph,calls):
    return graph.mark(calls)


def choice(graph,calls,use,signal,arm,cap,scalers):
    if arm == "original":
        return original(graph,calls)
    center, iqr = scalers[arm]
    values = calls.copy().astype(float)
    z = np.clip((signal[arm][use]-center)/iqr,-1,1)
    values[use,0] += cap * z
    np.testing.assert_array_equal(values[~use,0],calls[~use,0])
    assert np.max(np.abs(values[:,0]-calls[:,0])) <= cap+1e-12
    return graph.mark(values)


def safe_cut(all_marks, required, tolerated):
    absent, scores = 0,[]
    for day,rows in all_marks.items():
        match = {identity:score for score,role,identity,_ in rows if role=="tp"}
        absent += len(required[day] - match.keys())
        scores.extend(match[identity] for identity in required[day] & match.keys())
    if absent > tolerated:
        return None,absent
    return sorted(scores)[tolerated-absent],absent


def ranks(frames, amplitude, arm, scales):
    return {day:choice(*values,arm,amplitude,scales) for day,values in frames.items()}


def run(project,data,output):
    selfcheck()
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/s) for s in ("tools_local","power_rd_projection","local_rd_input","")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_joshi_rd_cfar_baseline/cfar.py")))
    evaluation = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_budget_recovery/replay.py")))
    models = fit(r,project,data)
    early = {d:input_frame(r,cfar,project,data,d,models) for d in DAYS[:2]}
    early_graph = {day:source[0] for day,source in early.items()}
    early_base = {d:original(*frame[:2]) for d,frame in early.items()}
    required = {day:{j for score,role,j,_ in rows if role=="tp" and score>=r.CUT}
                for day,rows in early_base.items()}
    assert [len(required[d]) for d in DAYS[:2]] == [22,49]
    scales = {}
    for arm in ARMS[1:]:
        x = np.concatenate([v[arm][support & (calls[:,0]>=r.CUT)] for _,calls,support,v in early.values()])
        lo,median,hi = np.quantile(x,[.25,.5,.75])
        scales[arm] = (float(median),float(max(hi-lo,.05)))
    locks = {}
    n,area = r.engine.EXPECTED_TRAIN_AND_LOCK
    for amp in AMPLITUDES:
        scheme = {}
        for arm in ARMS:
            mark = ranks(early,amp,arm,scales)
            points = {}
            for tolerance in TOLERANCE:
                cut,absent = safe_cut(mark,required,tolerance)
                used = "original" if cut is None else arm
                if cut is None:
                    cut = safe_cut(early_base,required,tolerance)[0]
                point, support = metrics(evaluation,early_base if used=="original" else mark,
                                          early_graph,cut,n,area)
                loss = {d:len(required[d] - support[d]["hits"]) for d in DAYS[:2]}
                assert sum(loss.values())<=tolerance
                points[str(tolerance)] = {"cut":cut,"arm":used,"baseline_reference_ids_lost":loss,
                                           "baseline_ids_without_final_assignment":absent,
                                           "calibration_ship_and_charged":[point["tp"],point["fp"]]}
            strict = evaluation.curve(mark,math.floor(area/1000),math.ceil(.8*n))["area_precision90"]
            scheme[arm] = {"maximum_july_loss":points,"strict":strict}
        locks[str(amp)] = scheme
    save(output/"anchored_lock.json", {"protocol_sha256":sha256((HERE/"ANCHOR_PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        "primary_protocol_already_completed":True,"amplitudes":AMPLITUDES,"scales":scales,
        "selected_july_rule": locks,"late_labels_not_used_for_any_selection":True,
        "formal_confirmation_scored": False})
    print("Wrote July anchored lock",flush=True)

    late = {d: input_frame(r,cfar,project,data,d,models) for d in DAYS[2:]}
    late_graph = {d:row[0] for d,row in late.items()}
    area,n = r.engine.SCOPES["full"]
    baseline = {day:original(*row[:2]) for day,row in late.items()}
    base, base_sets = metrics(evaluation,baseline,late_graph,r.CUT,n,area)
    assert (base["tp"],base["fp"]) == (136,631)
    outcomes = {}
    for amp in AMPLITUDES:
        scheme = {}
        for arm in ARMS:
            mark = ranks(late,amp,arm,scales)
            stored = locks[str(amp)][arm]
            diagnostic = evaluation.curve(mark,math.floor(area/1000),math.ceil(.8*n))
            workpoints = [(f"july_loss_{key}", z["cut"], baseline if z["arm"]=="original" else mark)
                           for key,z in stored["maximum_july_loss"].items()]
            workpoints += [
                ("fixed_original_threshold",r.CUT,mark),
                ("july_strict",stored["strict"],mark),
                ("late_same_132_diagnostic",diagnostic["at_target"],mark),
                ("late_budget_3_only_diagnostic",diagnostic["area"],mark),
                ("late_budget_3_precision90_diagnostic",diagnostic["area_precision90"],mark)]
            results = {}
            for name,cut,selected in workpoints:
                point,keep = metrics(evaluation,selected,late_graph,cut,n,area)
                point["versus_original_high_counterfactual"] = evaluation.turnover(base_sets,keep,late_graph)
                results[name] = point
            scheme[arm] = results
        outcomes[str(amp)] = scheme
    save(output/"anchored_results.json", {"area_km2":area,"reference_ships":n,"original_high":base,
        "outcomes":outcomes,"lock_sha256":sha256((output/"anchored_lock.json").read_bytes()).hexdigest(),
        "formal_confirmation_scored":False})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project",type=Path)
    cli.add_argument("data",type=Path)
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    if args.verify:
        names=("anchored_lock.json","anchored_results.json")
        with TemporaryDirectory(prefix="west_rd_spread_anchor_verify_") as tmp:
            run(args.project,args.data,Path(tmp))
            assert all((HERE/name).read_bytes()==(Path(tmp)/name).read_bytes() for name in names)
        save(HERE/"anchored_verification.json", {"byte_exact_sha256": {name:
                              sha256((HERE/name).read_bytes()).hexdigest() for name in names}})
    else:
        assert not (HERE/"anchored_lock.json").exists()
        run(args.project,args.data,HERE)

