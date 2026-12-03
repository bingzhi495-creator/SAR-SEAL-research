"""Measure whether local-score gains come from RD contrasts or score flexibility."""

import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

TOP = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TOP))
spec = spec_from_file_location("aperture_scale_study", TOP / "study.py")
module = module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
from aperture_scale_study import (EARLY, LATE, TRAIN_DAY, SCOPES, MODES, RETRO, RD_CUT, WIDTHS,
                   EXPECTED_TRAIN_AND_LOCK, audit, by_scope, choose, earlier_score, fit,
                   fit_linear, labelled, open_bank, points, rank_inputs, references, save,
                   scene, scene_for, sphere, two_dates, unique_at, original, correction, designs)

HERE = Path(__file__).resolve().parent
TESTS = ("common_local","common_score","all_local","all_score")
ARMS = TESTS + tuple("catalogue_" + name for name in TESTS)


def basis(values):
    z = np.tanh((values[:,0] - RD_CUT) / 2.)
    fill = np.clip(values[:,1], 0., 1.)
    powers = [(degree-k,k) for degree in range(6) for k in range(degree+1)][:19]
    return np.column_stack([z**i * fill**j for i,j in powers])


def local_design(values):
    return designs(values,np.zeros((len(values),4,4)))["local"]


def train(data, project):
    learned, audit_fit = fit(data,project)
    local = open_bank(data,project,TRAIN_DAY,"train")
    common = by_scope(data,project,TRAIN_DAY,("train",))["train"]
    rows, roles, _ = labelled(data,project,TRAIN_DAY,local.calls)
    idx = rows[common.support[rows] & (roles > 0)]
    roles = roles[common.support[rows] & (roles > 0)]
    score, score_info = fit_linear(basis(local.variables)[idx], np.where(roles == 2,1.,-1.))
    lock = audit.read(TOP/"lock.json")
    assert audit_fit == lock["fit"]
    return {"local":learned["local"],"score":score}, dict(score_info,
            score_control_sha256=sha256(score.astype("<f8").tobytes()).hexdigest(),
            unchanged_parent_local_sha256=audit_fit["heads"]["local"]["coefficients_sha256"])


def signals(data, project, day, scopes):
    shared = by_scope(data, project, day, scopes)
    return {
        scope: frame(data, project, day, scope, shared[scope]) for scope in scopes
    }


def frame(data, project, day, scope, shared):
    l = open_bank(data,project,day,scope)
    np.testing.assert_array_equal(l.calls,shared.calls)
    assert np.all(shared.support <= l.valid)
    return l.calls, {"common":shared.support,"all":l.valid}, {"local":local_design(l.variables),"score":basis(l.variables)}


def apply(inputs, graph, hist, arm, coef, strength):
    switched = arm.removeprefix("catalogue_")
    scope, source = switched.split("_")
    calls, valid, x = inputs
    new = correction(calls,valid[scope],x[source],coef[source],strength)
    return graph.mark(new[~hist] if arm.startswith("catalogue_") else new)


def workpoints(data, project, output):
    models, fit_info = train(data,project)
    n, area = EXPECTED_TRAIN_AND_LOCK
    cal = {}
    for d in EARLY:
        f = signals(data,project,d,("full",))["full"]
        truth, grid = references(project,data,d)
        p = sphere(f[0],grid)
        g,_ = scene(f[0],p,truth)
        cal[d] = f,g,two_dates(project,p)
    trials={}
    for k in ARMS:
        comparisons=[]
        for width in WIDTHS:
            marked = {d: apply(f,g,h,k,models,width) for d,(f,g,h) in cal.items()}
            comparisons.append(dict(strength=width,**points(rank_inputs(marked),n,area,MODES)))
        trials[k]=comparisons
    selected={k:{mode:choose(v,mode) for mode in MODES} for k,v in trials.items()}
    parent = audit.read(TOP/"lock.json")["thresholds"]
    for pref in ("","catalogue_"):
        assert selected[pref+"common_local"] == parent[pref+"local"]
    save(output,dict(selected=selected,trials=trials,fit=fit_info,
                     phase="development follow-up after shared-support replay",
                     plan_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                     source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                     late_references_used_for_followup_lock=False,formal_confirmation_scored=False))


def evaluate(data, project, lock, result):
    saved = audit.read(lock)
    assert not saved["late_references_used_for_followup_lock"] and not saved["formal_confirmation_scored"]
    assert saved["plan_sha256"] == sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()
    assert saved["source_sha256"] == sha256(Path(__file__).read_bytes()).hexdigest()
    models,fit_info = train(data,project)
    assert fit_info == saved["fit"]
    parent = audit.read(TOP/"results.json")["scopes"]
    out={}
    views={d:signals(data,project,d,("full","sub")) for d in LATE}
    for scope,(area,n) in SCOPES.items():
        test={}
        for d in LATE:
            f=views[d][scope]
            origin=audit.origin(data,d,original(data,d,"full"))
            r=audit.references(project,data,d,origin)[scope]
            graph=scene_for(f[0],r,origin)
            test[d]=f,graph,two_dates(project,graph.positions)
        assert sum(len(g.ship_ids) for _,g,_ in test.values()) == n
        arms={}
        for k in ARMS:
            def capture(w):
                return {d:apply(f,g,h,k,models,w) for d,(f,g,h) in test.items()}
            locks, targeted, unique = {}, None, {}
            for mode,cfg in saved["selected"][k].items():
                rows = capture(cfg["strength"])
                t = cfg["point"]["threshold"] if cfg["point"] else None
                ranked=rank_inputs(rows)
                locks[mode]=earlier_score.snapshot(ranked,t,n,area)
                unique[mode]=sum(unique_at(test[d][1],r,t) for d,r in rows.items())
                if mode=="cal_recall80":
                    targeted=points(ranked,n,area,RETRO)
            fixed=rank_inputs(capture(1.))
            arms[k]=dict(locked=locks,retrospective=targeted,unique_120m=unique,
                         fixed_width1=dict(common=earlier_score.snapshot(fixed,RD_CUT,n,area),
                                           retrospective=points(fixed,n,area,RETRO)))
        for prefix in ("","catalogue_"):
            previous=parent[scope]["methods"][prefix+"local"]
            assert all(arms[prefix+"common_local"][k] == previous[k] for k in ("locked","retrospective","unique_120m"))
        cover={d:{k:dict(total=int(m.sum()),high=int((m & (f[0][:,0]>=RD_CUT)).sum())) for k,m in f[1].items()}
               for d,(f,_,_) in test.items()}
        out[scope]=dict(arms=arms,coverage=cover,ships=n,area_km2=area,extra_budget=int(area//1000))
    save(result,dict(scopes=out,lock_sha256=sha256(lock.read_bytes()).hexdigest(),
                     parent_common_local_exact=True, formal_confirmation_scored=False))


def verify(data, project):
    with TemporaryDirectory(prefix="west_rd_local_followup_") as directory:
        a,b = [Path(directory)/name for name in ("lock.json","results.json")]
        workpoints(data,project,a)
        evaluate(data,project,a,b)
        digests={}
        for p in (a,b):
            assert p.read_bytes() == (HERE/p.name).read_bytes()
            digests[p.name]=sha256(p.read_bytes()).hexdigest()
        save(HERE/"verification.json",dict(byte_exact=digests,shared_support_local_exact=True,
                                             formal_confirmation_scored=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("calibrate","replay","verify"))
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    a=p.parse_args()
    lock=HERE/"lock.json"
    if a.phase=="calibrate":
        workpoints(a.data,a.project,lock)
    elif a.phase=="replay":
        evaluate(a.data,a.project,lock,HERE/"results.json")
    else:
        verify(a.data,a.project)

