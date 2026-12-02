"""Train nonlinear gate heads on early unique public anchors and complete weak-background populations."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"candidate_background_control"))
import fit_and_score as prior

NAMES=("brightness","paired_shape","rotated_shape")
I,J=np.triu_indices(12)

def collect(data,day):
    from score_ground import mark_scene
    early_known,is_ship,_,_=prior.samples(day,data)
    with np.load(data/"peak_aligned_identity"/f"{day}_blind.npz") as previous:
        calls=previous["calls"]
        fields=previous["features"][:,:24].astype("f8")
    lookup={v.tobytes():i for i,v in enumerate(fields)}
    assert len(lookup)==len(fields)
    known=np.array([lookup[v.tobytes()] for v in early_known])
    with np.load(data/HERE.name/f"features_{day}.npz") as f:
        assert np.array_equal(calls,f["train_calls"])
        feats=f["train_features"];ok=f["train_valid"]
    pop,_,_=prior.audit.geometry(day,data)
    events=[(row["role"],row["xyz"]) for row in pop]
    geo=prior.audit.scan.geometry(day)
    aff=geo[5]*prior.audit.scan.geolibs()[0].scale(2)
    alarms=prior.xyz(calls,geo[-1],aff)
    pts=np.stack([v[1] for v in alarms])
    marked,merged=mark_scene(events,alarms)
    assert not merged and np.array_equal([s for s,_ in marked],calls[:,0])
    near=cKDTree(prior.source_points(day)).query(pts,k=1)[0]
    weak=(near>600.)&np.asarray([k=="unmatched" for _,k in marked])
    block=calls[:,1:].astype(int)//512
    blocks=np.unique(block[known],axis=0)
    strata=[];high=0;other=0;weak_before=0
    for r,c in blocks:
        area=(block[:,0]==r)&(block[:,1]==c)
        weak_before+=int((area&weak).sum())
        idx=np.flatnonzero(area&weak&ok)
        if not len(idx):
            continue
        assert np.all(calls[idx[:-1],0]>=calls[idx[1:],0])
        nh=(len(idx)+9)//10
        for code,rows in ((2,idx[:nh]),(3,idx[nh:])):
            if len(rows):
                strata.append((code,rows))
        high+=nh;other+=len(idx)-nh
    valid_known=ok[known]
    indexed=[(0,known[(~is_ship)&valid_known]),(1,known[is_ship&valid_known]),*strata]
    assert len(np.unique(np.concatenate([a for _,a in indexed])))==sum(len(a) for _,a in indexed)
    report=dict(original_ships=int(is_ship.sum()),original_nonships=int((~is_ship).sum()),
        complete_ships=int((is_ship&valid_known).sum()),complete_nonships=int((~is_ship&valid_known).sum()),
        anchor_blocks=len(blocks),weak_far_original=weak_before,complete_top_decile=high,complete_remainder=other,
        complete_top_blocks=sum(role==2 for role,_ in strata),complete_remainder_blocks=sum(role==3 for role,_ in strata))
    return [(role,feats[rows]) for role,rows in indexed if len(rows)],report

def design(raw,mean,std):
    x=((raw-mean)/std).clip(-4,4)
    return np.c_[np.ones(len(x)),x,x[:,I]*x[:,J]]

def weights_and_targets(items):
    pieces=[];weights=[];labels=[]
    hist=Counter()
    for role,x in items:
        hist[role]+=(len(x) if role<2 else 1)
    for role,x in items:
        share=(.4,.4,.1,.1)[role]
        weight=share/hist[role] if role<2 else share/(hist[role]*len(x))
        pieces.append(x);labels.extend([int(role==1)]*len(x));weights.extend([weight]*len(x))
    ws=np.asarray(weights)
    assert abs(ws.sum()-1)<1e-10
    return np.vstack(pieces),np.asarray(labels),ws

def fit(data):
    prior.audit.scan.geolibs()
    inputs=[];admission={}
    for day in prior.EARLY:
        part,stats=collect(data,day)
        inputs.extend(part);admission[day]=stats
    all_raw,labels,ws=weights_and_targets(inputs)
    stored={};stats={}
    for j,name in enumerate(NAMES):
        raw=all_raw[:,j]
        mean=ws@raw
        std=np.sqrt(ws@(raw-mean)**2)
        std=np.where(std>1e-8,std,1.)
        X=design(raw,mean,std)
        def loss(beta):
            f=X@beta
            risk=ws@(np.logaddexp(0,f)-labels*f)+.05*np.dot(beta[1:],beta[1:])
            gradient=X.T@(ws*(expit(f)-labels))
            gradient[1:]+=.1*beta[1:]
            return risk,gradient
        res=minimize(loss,np.zeros(X.shape[1]),method="L-BFGS-B",jac=True,
                     options=dict(maxiter=500,ftol=1e-13,gtol=1e-8))
        assert res.success and res.fun<np.log(2)
        stored[name+"_mean"]=mean;stored[name+"_std"]=std;stored[name+"_beta"]=res.x
        stats[name]=dict(coefficients=len(res.x),loss=float(res.fun),iterations=int(res.nit),
                          max_abs_gradient=float(np.max(np.abs(loss(res.x)[1]))))
    np.savez(data/HERE.name/"heads.npz",**stored)
    save(HERE/"training.json",dict(by_date=admission,loss_weight=dict(ship=.4,explicit_nonship=.4,
        weak_high=.1,weak_other=.1),penalty=.1,models=stats))
    print("training",admission,flush=True)

def apply(data,day):
    cache=data/HERE.name
    support={}
    with np.load(cache/f"features_{day}.npz") as src,np.load(cache/"heads.npz") as heads:
        for scope in (("full",) if day in prior.EARLY else ("full","sub")):
            feat,ok,pair,bank=(src[f"{scope}_{key}"] for key in ("features","valid","seed_logits","calls"))
            scores={"ordinary":bank}
            lo,hi=pair.min(1),pair.max(1);base=bank[:,0]
            assert np.all((base>=lo)&(base<=hi))
            checks={}
            for j,name in enumerate(NAMES):
                x=design(feat[ok,j],heads[name+"_mean"],heads[name+"_std"])
                gate=2*expit(x@heads[name+"_beta"])-1
                values=base.copy()
                values[ok]=np.clip(base[ok]+.5*(hi[ok]-lo[ok])*gate,lo[ok],hi[ok])
                assert np.all(values>=lo) and np.all(values<=hi) and np.array_equal(values[~ok],base[~ok])
                order=np.argsort(-values,kind="stable")
                scores[name]=np.column_stack((values[order],bank[order,1:]))
                assert np.array_equal(scores[name][np.argsort(order),1:],bank[:,1:])
                change=values-base
                checks[name]=dict(abs_logit_change_median=float(np.median(abs(change))),
                    abs_logit_change_p95=float(np.percentile(abs(change),95)),inside_both_seed_limits_all=True)
            suffix="_sub" if scope=="sub" else ""
            np.savez_compressed(cache/f"{day}{suffix}_calls.npz",**scores)
            support[scope]=dict(candidates=len(bank),supported=int(ok.sum()),models=checks)
    legacy=prior.get(HERE.parent/"candidate_background_control"/f"scan_{day}.json")
    assert support["full"]["candidates"]==legacy["fixed_candidates"]["full"]
    legacy["gate_checks"]=support
    save(HERE/f"scan_{day}.json",legacy)

def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")

def run(stage,data):
    scorer=prior.evaluate_heads;scorer.HERE=HERE
    if stage=="july":
        fit(data)
        for day in prior.EARLY:
            apply(data,day)
        scorer.calibrate(data)
    else:
        assert prior.get(HERE/"thresholds.json")["ships"]==88
        for day in prior.LATER:
            apply(data,day)
        scorer.evaluate(data)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("july","later"));p.add_argument("data",type=Path)
    a=p.parse_args()
    run(a.stage,a.data)

