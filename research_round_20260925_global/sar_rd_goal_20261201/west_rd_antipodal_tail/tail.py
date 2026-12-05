"""Exact West alarm-tail replay of paired antipodal even angular RD structure."""

import argparse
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
from sklearn.metrics import roc_auc_score


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ("20200719", "20200724", "20200824", "20200910")
ARMS = ("original", "center_and_mask", "angular_magnitude", "rotated_far", "donor_far", "aligned_axes")
CAP = .5
SEED = 71991
MIN_DIRECTIONS = (3, 4)
x, y = (np.indices((5,5)) - 2)[::-1]
RADIUS = np.maximum(np.abs(x), np.abs(y))
HALF = (x > 0) | ((x == 0) & (y > 0))
DESIGN = np.stack((np.ones_like(x), np.cos(2*np.arctan2(y,x)), np.sin(2*np.arctan2(y,x))),axis=-1)


def quadrupole(p, mask, ring):
    region = HALF & (RADIUS == ring)
    minus = region[::-1, ::-1]
    valid = mask[:,region] & mask[:,minus][:,::-1]
    v = (p[:,:,region] + p[:,:,minus][:,:,::-1]) / 2
    count = valid.sum(axis=1)
    mean = np.sum(np.where(valid[:,None],v,0.),axis=2)/np.maximum(count[:,None],1)
    center = np.where(valid[:,None],v-mean[:,:,None],0.)
    rms = np.sqrt(np.sum(np.square(center),axis=2)/np.maximum(count[:,None],1))
    normalized = center / np.maximum(rms[:,:,None],.25)
    a = DESIGN[region]
    weighted = valid[:,:,None] * a
    gram = a.T @ weighted
    full_rank = np.linalg.eigvalsh(gram)[:,0] > .05
    rhs = weighted.swapaxes(1,2) @ normalized.swapaxes(1,2)
    coef = np.linalg.solve(gram + np.diag([1e-10,.05,.05]),rhs)
    q = coef[:,1] + 1j*coef[:,2]
    return q,count,full_rank


def shifted(scores, counts, ready):
    rng = np.random.default_rng(SEED)
    indices = np.flatnonzero(ready)
    assigned = np.full(len(scores),-1,dtype=int)
    logit_bin = np.floor(scores*2).astype(int)
    strata = np.column_stack((logit_bin,counts[:,0],counts[:,1]//2))
    for group in (strata,strata[:,:1],strata[:,:0]):
        pool = indices[assigned[indices]==-1]
        if len(pool)<2:
            break
        _, tag = np.unique(group[pool],axis=0,return_inverse=True)
        for k in np.unique(tag):
            chosen = pool[tag==k]
            if len(chosen)>1:
                order = rng.permutation(chosen)
                assigned[order] = np.roll(order,1)
    valid = np.flatnonzero(assigned>=0)
    assert np.array_equal(np.sort(assigned[valid]),valid)
    assert np.all(assigned[valid]!=valid)
    return assigned


def measure(p, mask, raw_score):
    u, count_u, rank_u = quadrupole(p,mask,1)
    v, count_v, rank_v = quadrupole(p,mask,2)
    counts = np.column_stack((count_u,count_v))
    ready = mask[:,2,2] & rank_u & rank_v & np.all(counts>=MIN_DIRECTIONS,axis=1)
    d = shifted(raw_score,counts,ready)
    ready &= d>=0
    joined = u*v.conj()
    wrong = u*v[d].conj()
    near = mask & (RADIUS>0)
    background = np.sum(np.where(near[:,None],p,0.),axis=(2,3))/np.maximum(near.sum(axis=(1,2))[:,None],1)
    base = np.column_stack((counts,p[:,:,2,2]-background))
    arms = {name: np.column_stack((base,feature)) for name,feature in
            zip(ARMS[1:],(np.zeros((len(p),2)),np.abs(joined),joined.imag,wrong.real,joined.real),strict=True)}
    return ready,arms


def checks():
    mask = np.ones((4,5,5),dtype=bool)
    parallel = DESIGN[...,1]
    rotated = DESIGN[...,2]
    models = np.stack((5+3*x-4*y, 2*(x*x+y*y), parallel, np.where(RADIUS==2,rotated,parallel)))
    z = np.repeat(models[:,None],2,axis=1)
    u,cu,_ = quadrupole(z,mask,1)
    v,cv,_ = quadrupole(z,mask,2)
    assert (cu==4).all() and (cv==8).all()
    np.testing.assert_allclose(u[:2],0,atol=1e-12)
    np.testing.assert_allclose(v[:2],0,atol=1e-12)
    prod = u*v.conj()
    assert np.min(prod[2].real) > 1.8 and np.max(np.abs(prod[2].imag))<1e-8
    assert np.min(np.abs(prod[3].imag))>1.8 and np.max(np.abs(prod[3].real))<1e-8
    assert np.all(shifted(np.arange(4),np.column_stack((cu,cv)),np.ones(4,dtype=bool))>=0)
    return {"complete_inner_pairs":int(cu[0]),"complete_outer_pairs":int(cv[0]),
            "affine_max_even_direction_response":float(np.max(np.abs(np.r_[u[0],v[0]]))),
            "radial_max_even_direction_response":float(np.max(np.abs(np.r_[u[1],v[1]]))),
            "two_aligned_real":float(prod[2,0].real),"outer_45_rotated_imag":float(prod[3,0].imag)}


def load(r,data,day,scope,calls):
    assert day in DAYS and scope in ("train","full")
    path = r.engine.audit.ordinary(data/"rd_masked_patch_rank"/f"{day}_patches.npz")
    with np.load(path,allow_pickle=False) as f:
        current,p,mask = (f[f"{scope}_{name}"] for name in ("calls","patches","mask"))
    np.testing.assert_array_equal(calls,current)
    assert p.shape==(len(calls),2,5,5) and mask.shape==(len(calls),5,5)
    assert np.isfinite(p).all() and np.all(mask[:,2,2])
    return measure(p.astype(float),mask,calls[:,0])


def normalize(x, center, scale):
    return np.clip((x-center)/scale,-5.,5.)


def fit(r,data,project):
    rows, counts = [], {}
    for day in DAYS[:2]:
        train = r.engine.open_bank(data,project,day,"train").calls
        cal = r.engine.original(data,day,"full")
        assert not set(map(tuple,train[:,1:])).intersection(map(tuple,cal[:,1:]))
        ids, role, _ = r.engine.labelled(data,project,day,train)
        use, features = load(r,data,day,"train",train)
        high = train[ids,0]>=r.CUT
        yes,no = ids[high & (role==2) & use[ids]], ids[high & (role==1) & use[ids]]
        within = np.abs(train[yes,0,None]-train[no,0])<=.5
        p,n = np.nonzero(within)
        counts[day] = {"original_high_known_ship":int(np.sum(high & (role==2))),
                       "original_high_known_nonship":int(np.sum(high & (role==1))),
                       "supported_ship":len(yes),"supported_nonship":len(no),
                       "participating_unique_ship":len(np.unique(p)),
                       "participating_unique_nonship":len(np.unique(n)),"near_score_pairs":len(p)}
        if len(p):
            magnitude = within.sum(axis=0)[n]
            rows.append((train,features,yes[p],no[n],1/magnitude))
    assert rows
    anchors = np.concatenate([calls[p,0]-calls[n,0] for calls,_,p,n,_ in rows])
    weights = np.concatenate([w for *_,w in rows])
    weights /= weights.sum()
    fitted = {}
    for arm in ARMS[1:]:
        cohort = np.vstack([features[arm][np.unique(np.r_[p,n])] for _,features,p,n,_ in rows])
        q1, center, q3 = np.quantile(cohort,[.25,.5,.75],axis=0)
        scale = np.maximum(q3-q1,.05)
        dx = np.vstack([normalize(f[arm][p],center,scale)-normalize(f[arm][n],center,scale)
                         for _,f,p,n,_ in rows])
        def loss(w):
            z = anchors + dx @ w
            return (weights @ np.logaddexp(0,-z)+.05*np.square(w).sum(),
                    -(weights*expit(-z)) @ dx + .1*w)
        result = minimize(loss,np.zeros(dx.shape[1]),jac=True,method="L-BFGS-B",
                          options={"maxiter":300,"gtol":1e-9})
        assert result.success
        fitted[arm] = (center,scale,result.x)
        counts[arm] = {"linear_coefficients":len(result.x),"iterations":int(result.nit),
                       "pair_objective_initial":float(loss(np.zeros(dx.shape[1]))[0]),
                       "pair_objective_final":float(result.fun)}
    return fitted,counts


def frame(r,cfar,data,project,day,fitted):
    calls = r.engine.original(data,day,"full")
    good,features = load(r,data,day,"full",calls)
    graph,_,_ = cfar.attach(r,data,project,day,"full",(calls,calls,None),day in DAYS[:2])
    marks = {"original":graph.mark(calls)}
    for arm,(center,scale,w) in fitted.items():
        amended = calls.astype(float)
        amended[good,0] += np.clip(normalize(features[arm][good],center,scale) @ w,-CAP,CAP)
        np.testing.assert_array_equal(amended[~good,0],calls[~good,0])
        marks[arm] = graph.mark(amended)
    high = calls[:,0]>=r.CUT
    by_index = {graph.order[tuple(row[1:])]:i for i,row in enumerate(calls)}
    roles = {}
    for _,role,_,ix in marks["original"]:
        i = by_index[ix]
        if high[i]:
            bucket=roles.setdefault(role,{"baseline_total":0,"supported":0})
            bucket["baseline_total"] += 1
            bucket["supported"] += int(good[i])
    print(day,len(calls),int(good.sum()),int(high.sum()),int((high & good).sum()),flush=True)
    return graph,marks,{"original_bank":len(calls),"supported":int(good.sum()),"roles_original_high":roles}


def spec(evaluator,frames,n,area):
    graphs={day:all_values[0] for day,all_values in frames.items()}
    marks={arm:{day:all_values[1][arm] for day,all_values in frames.items()} for arm in ARMS}
    output={}
    for arm,m in marks.items():
        a = evaluator.curve(m,floor(area/1000),ceil(.8*n))
        b = evaluator.curve(m,3,ceil(.8*n))
        output[arm]={"area":a["area"],"area_precision90":a["area_precision90"],
                     "absolute3":b["area"],"absolute3_precision90":b["area_precision90"],"recall80":a["at_target"]}
    return graphs,marks,output


def stats(evaluator,marks,graphs,cut,n,area):
    point, _ = evaluator.snapshot(marks,graphs,cut)
    fn = point["tp"]
    fp = point["fp"]
    point["recall"] = fn/n
    point["precision"] = fn/(fn+fp) if fn+fp else None
    point["engineering_joint_pass"] = fn>=ceil(.8*n) and fp<=floor(area/1000) and fn>=9*fp
    return point


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def run(project,data,out):
    sanity = checks()
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/s) for s in ("tools_local","power_rd_projection","local_rd_input","")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_joshi_rd_cfar_baseline/cfar.py")))
    evaluator = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_budget_recovery/replay.py")))
    fitted,counts = fit(r,data,project)
    early = {d:frame(r,cfar,data,project,d,fitted) for d in DAYS[:2]}
    n,area = r.engine.EXPECTED_TRAIN_AND_LOCK
    graphs,marks,locks = spec(evaluator,early,n,area)
    test = stats(evaluator,marks["original"],graphs,r.CUT,n,area)
    assert test["tp"]==71
    lock={"protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),"fit":counts,
          "selfcheck":sanity,"july_area_km2":area,"july_reference_ships":n,
          "july_support":{d:values[2] for d,values in early.items()},
          "late_feature_or_truth_read_before_writing_july_lock":False,
          "thresholds":{arm:{mode:stats(evaluator,marks[arm],graphs,cut,n,area) for mode,cut in z.items()}
                        for arm,z in locks.items()},"formal_confirmation_scored":False}
    save(out/"lock.json",lock)
    print("July locked",flush=True)
    late = {d:frame(r,cfar,data,project,d,fitted) for d in DAYS[2:]}
    area,n = r.engine.SCOPES["full"]
    graphs,marks,diagnostic = spec(evaluator,late,n,area)
    base = stats(evaluator,marks["original"],graphs,r.CUT,n,area)
    assert (base["tp"],base["fp"]) == (136,631)
    results={}
    for arm in ARMS:
        frozen = {mode:stats(evaluator,marks[arm],graphs,cut,n,area) for mode,cut in locks[arm].items()}
        frozen["fixed_original_cut"] = stats(evaluator,marks[arm],graphs,r.CUT,n,area)
        curves = {mode:stats(evaluator,marks[arm],graphs,cut,n,area) for mode,cut in diagnostic[arm].items()}
        known={}
        for day in DAYS[2:]:
            stage = [row for row in marks["original"][day] if row[0]>=r.CUT and row[1] in ("tp","explicit_nonship")]
            new = {ix:score for score,_,_,ix in marks[arm][day]}
            truth = [role=="tp" for _,role,_,ix in stage]
            known[day] = {"ship":sum(truth),"explicit_nonship":len(stage)-sum(truth),
                          "auroc":float(roc_auc_score(truth,[new[ix] for *_,ix in stage]))}
        results[arm]={"july_frozen_on_late":frozen,"late_diagnostics":curves,"known_high_auroc":known}
    save(out/"results.json",{"late_area_km2":area,"late_reference_ships":n,
         "late_support":{d:v[2] for d,v in late.items()},"arms":results,
         "lock_sha256":sha256((out/"lock.json").read_bytes()).hexdigest(),"formal_confirmation_scored":False})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project",nargs="?",type=Path)
    cli.add_argument("data",nargs="?",type=Path)
    cli.add_argument("--selfcheck",action="store_true")
    cli.add_argument("--verify",action="store_true")
    a=cli.parse_args()
    if a.selfcheck:
        print(checks())
    elif a.verify:
        files=("lock.json","results.json")
        with TemporaryDirectory(prefix="west_rd_antipodal_verify_") as temporary:
            out=Path(temporary)
            run(a.project,a.data,out)
            assert all((out/name).read_bytes()==(HERE/name).read_bytes() for name in files)
        save(HERE/"verification.json",{"byte_exact_sha256":{file:sha256((HERE/file).read_bytes()).hexdigest()
               for file in files}})
    else:
        assert not (HERE/"lock.json").exists()
        run(a.project,a.data,HERE)

