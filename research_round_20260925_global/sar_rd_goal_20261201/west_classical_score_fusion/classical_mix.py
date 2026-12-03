"""Fuse existing classical West RD scores on their exact real candidate support."""
import argparse
from hashlib import sha256
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
from scipy.special import ndtri

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
PARENT=PUBLIC/"west_joshi_rd_cfar_baseline"
cfar=SimpleNamespace(**runpy.run_path(str(PARENT/"cfar.py")))
SINGLES=cfar.ARMS
MIXES=("ratio_family","classical_fusion","uncensored_fusion","swapped_223","swapped_617")
ARMS=(*SINGLES,*MIXES)
PROB=np.array([.05,.25,.5,.75,.95])
NORMAL=ndtri(PROB)


def coordinate(values):
    a=values.copy()
    a[:,2:]=np.log1p(a[:,2:])
    return a


def calibrate(values):
    positions=np.quantile(coordinate(values),PROB,axis=0)
    fitted={}
    for j,arm in enumerate(SINGLES):
        q=positions[:,j]
        levels,groups=np.unique(q,return_inverse=True)
        expected=np.bincount(groups,weights=NORMAL)/np.bincount(groups)
        run=max(q[3]-q[1],.05)
        fitted[arm]={"points":levels.tolist(),"normal_quantiles":expected.tolist(),"iqr_floor":float(run)}
    return fitted


def normalize(values,fitted):
    a=coordinate(values)
    out=np.zeros_like(a)
    for j,arm in enumerate(SINGLES):
        s=fitted[arm]
        q,z=np.array(s["points"]),np.array(s["normal_quantiles"])
        sampled=np.interp(a[:,j],q,z)
        runoff=a[:,j]-np.clip(a[:,j],q[0],q[-1])
        out[:,j]=np.clip(sampled+runoff/s["iqr_floor"],-8.,8.)
    return out


def donor(base,score,day,seed):
    shuffled=score.copy()
    band=np.floor(base/.5).astype(int)
    for g in np.unique(band):
        chosen=np.flatnonzero(band==g)
        order=np.random.default_rng(np.random.SeedSequence([int(day),seed,int(g)%2**32])).permutation(chosen)
        if len(order)>1:
            shuffled[order]=score[np.roll(order,len(order)//2)]
    return shuffled


def combine(scores,base,day,scalers):
    valid=np.isfinite(scores).all(1)
    z=normalize(scores[valid],scalers)
    ratio=.5*(z[:,0]+z[:,1])
    k=z[:,3]
    sample=base[valid]
    swap1=donor(sample,k,day,223)
    swap2=donor(sample,k,day,617)
    v=(ratio,.5*(ratio+k),.5*(ratio+z[:,2]),.5*(ratio+swap1),.5*(ratio+swap2))
    result=np.full((len(base),len(ARMS)),np.nan)
    result[valid]=np.column_stack((scores[valid],*v))
    counts={"all_supported":int(valid.sum()),"swapped_223_changes":int(np.count_nonzero(swap1!=k)),
            "swapped_617_changes":int(np.count_nonzero(swap2!=k))}
    return result,counts


def scales_from_train(r,data):
    day=r.wind["EARLY"][1]
    with np.load(r.engine.audit.ordinary(data/"rd_local_scale_rank"/f"{day}_features.npz"),
                 allow_pickle=False) as a:
        x=a["train_calls"]
    x=x[x[:,0]>=r.CUT]
    c=r.engine.original(data,day,"full")
    seen={tuple(p) for p in x[:,1:]}
    assert not any(tuple(p) in seen for p in c[:,1:])
    values,meta=cfar.measure(r,data,day,{"training":x})
    observations=values["training"]
    finite=np.isfinite(observations).all(1)
    assert finite.sum()>35
    fit=calibrate(observations[finite])
    return fit,{"day":day,"case_count":len(x),"distinct_from_threshold_centers":True,
                "labels_used":False,"measure":meta}


def stage(r,data,day,scopes,scalers):
    scores,meta=cfar.prepare(r,data,day,scopes)
    fused,stats={},{}
    for scope,(whole,high,x) in scores.items():
        new,stats[scope]=combine(x,high[:,0],day,scalers)
        fused[scope]=whole,high,new
    return fused,stats,meta


def rank(r,frames,arm,gate=None):
    observed={}
    for day,(graph,high,score) in frames.items():
        valid=np.isfinite(score).all(1)
        if gate is not None:
            ix=~valid|(score[:,ARMS.index(arm)]>=gate)
            observed[day]=graph.mark(high[ix])
            continue
        calls=high[valid].copy()
        if arm!="original":
            calls[:,0]=score[valid,ARMS.index(arm)]
        observed[day]=graph.mark(calls)
    return r.engine.rank_inputs(observed)


def thresholds(r,frames):
    engine=r.engine
    score=engine.earlier_score
    n,area=engine.EXPECTED_TRAIN_AND_LOCK
    original=cfar.full_reference(r,frames)
    before=score.snapshot(original,r.CUT,n,area)
    required={k:v["tp"] for k,v in before["days"].items()}
    assert required=={"20200719":22,"20200724":49}
    visible=score.snapshot(rank(r,frames,"original"),r.CUT,n,area)["tp"]
    assert visible==45
    condition={}
    for method in ("original",*ARMS):
        rows=rank(r,frames,method)
        cut=score.summarize(rows,visible,area)["cal_recall80"]
        condition[method]=score.snapshot(rows,cut,visible,area)
    gated={}
    for j,method in enumerate(ARMS):
        inputs=np.concatenate([x[np.isfinite(x).all(1),j] for _,_,x in frames.values()])
        plan=[{"gate":None,"point":before}]
        for cut in np.unique(np.quantile(inputs,np.linspace(0.,1.,21))).tolist():
            rows=rank(r,frames,method,cut)
            plan.append({"gate":cut,"point":score.snapshot(rows,r.CUT,n,area)})
        legal=[q for q in plan if all(q["point"]["days"][d].get("tp",0)>=k for d,k in required.items())]
        chosen=min(legal,key=lambda q:(q["point"]["fp"],q["gate"] is not None,q["gate"] or 0.))
        gated[method]={"selected":chosen,"trials":plan}
    return {"required_early_day_hits":required,"shared_early_ship_matches":visible,"conditional":condition,"full_veto":gated}


def evaluate(r,frames,locked,n,area):
    score=r.engine.earlier_score
    full=cfar.full_reference(r,frames)
    original=rank(r,frames,"original")
    current_cut=locked["conditional"]["original"]["threshold"]
    wanted=score.snapshot(original,current_cut,n,area)["tp"]
    outlook={"full_pool_original_high":score.snapshot(full,r.CUT,n,area),"conditional_ranking":{},
             "full_pool_veto":{}}
    for arm,prior in locked["conditional"].items():
        marked=rank(r,frames,arm)
        selected=prior["threshold"]
        ap,same=cfar.prefix_metrics(marked,wanted)
        curve=score.summarize(marked,n,area)
        counts={d:cfar.prefix_metrics({d:p},0)[0] for d,p in marked.items()}
        outlet={"july_point":score.snapshot(marked,selected,n,area),"same_hits_posthoc":score.snapshot(marked,same,n,area),
                "posthoc_area_budget":score.snapshot(marked,curve["area"],n,area),"ap_on_common_pool":ap,
                "per_date_ap_on_common_pool":counts}
        outlook["conditional_ranking"][arm]=outlet
        if arm!="original":
            value=locked["full_veto"][arm]["selected"]["gate"]
            ranked=full if value is None else rank(r,frames,arm,value)
            outlook["full_pool_veto"][arm]=score.snapshot(ranked,r.CUT,n,area)
    return outlook


def run(data,project,output):
    r=SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    e=r.engine
    scalers,train=scales_from_train(r,data)
    early={d:stage(r,data,d,("full",),scalers) for d in r.wind["EARLY"]}
    frames={d:cfar.attach(r,data,project,d,"full",o[0]["full"],True) for d,o in early.items()}
    conditioning=thresholds(r,frames)
    location=output/"lock.json"
    e.save(location,{"training":train,"coordinates":scalers,"calibration_support":{d:o[1] for d,o in early.items()},
                     "operating_points":conditioning,"late_reference_read_before_lock":False})
    fingerprint=sha256(location.read_bytes()).hexdigest()
    print("July frozen",fingerprint,train["measure"]["common_support"],flush=True)
    late={d:stage(r,data,d,tuple(e.SCOPES),scalers) for d in r.wind["LATE"]}
    scored={}
    for scope,(area,n) in e.SCOPES.items():
        view={d:cfar.attach(r,data,project,d,scope,x[0][scope],False) for d,x in late.items()}
        scored[scope]=evaluate(r,view,conditioning,n,area)
        values=scored[scope]["conditional_ranking"]
        print(scope,{k:(x["july_point"]["tp"],x["july_point"]["fp"]) for k,x in values.items()},flush=True)
    prior=e.audit.read(PARENT/"results.json")["scopes"]
    for scope,v in scored.items():
        for arm in ("original",*SINGLES):
            assert v["conditional_ranking"][arm]["july_point"]==prior[scope]["conditional_on_common"][arm]["july_threshold_snapshot"]
            if arm!="original":
                assert v["full_pool_veto"][arm]==prior[scope]["full_rank_filter"][arm]
    e.save(output/"results.json",{"july_lock_sha256":fingerprint,"scopes":scored,
        "late_measurement":{d:o[2] for d,o in late.items()},"late_common_and_swaps":{d:o[1] for d,o in late.items()},
        "phase_new_changes":False,"new_raw_cache":False,"formal_confirmation_scored":False})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("--out",type=Path,default=HERE)
    args=p.parse_args()
    sys.path[:0]=[str(args.project/n) for n in ("tools_local","power_rd_projection","")]
    run(args.data,args.project,args.out)
