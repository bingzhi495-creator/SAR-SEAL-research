"""Fit a July spectral identity readout, lock its July thresholds, then replay complete later searches."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from features import HERE, PUBLIC, DAYS, POLAR, banks, get, put, retained, adapt, split, scan
from assessment import mark, reference_sets, report, perf

ARMS = ("baseline","power","true_shape","phase_shape","true_weights_phase_input")

def design(measure,arm):
    band = 10*np.log10(measure[:,0,0])
    if arm=="power":
        extra=np.zeros_like(measure[:,0,1:])
    else:
        j = 0 if arm=="true_shape" else 1
        extra=measure[:,j,1:]
    return np.column_stack((band,extra))

def identities(data):
    cache=data/HERE.name
    with np.load(cache/"july_train_anchors.npz") as a:
        valid=np.isfinite(a["measure"]).all(axis=(1,2))
        features,y=a["measure"][valid],a["label"][valid]
    output={}
    for arm in ARMS[1:4]:
        x=design(features,arm)
        assert min(np.bincount(y))>=10
        scale=StandardScaler().fit(x)
        X=scale.transform(x)
        fit=LogisticRegression(C=.5,class_weight="balanced",solver="lbfgs",max_iter=200).fit(X,y)
        assert int(fit.n_iter_[0])<200
        p=fit.predict_proba(X)[:,1]
        np.savez(cache/(arm+".npz"),mu=scale.mean_,std=scale.scale_,beta=fit.coef_[0],bias=fit.intercept_[0])
        decision=((x-scale.mean_)/scale.scale_) @ fit.coef_[0] + fit.intercept_[0]
        assert np.allclose(decision,fit.decision_function(X))
        output[arm]=dict(iterations=int(fit.n_iter_[0]),inside_training_auroc=float(roc_auc_score(y,p)),
                         inside_training_ap=float(average_precision_score(y,p)),dimensions=x.shape[1])
    put(HERE/"fit.json",dict(train_day=DAYS[0],admitted_ship=int(y.sum()),admitted_nonship=int(len(y)-y.sum()),
                model=output,regularization_C=.5,weak_background_train_rows=0,test_days_used_in_fit=0))

def score(data,day,bank):
    calls=banks(data,day)[bank]
    with np.load(data/HERE.name/f"{day}_{bank}.npz") as a:
        m=a["measure"]
    valid=np.isfinite(m).all(axis=(1,2))
    assert len(m)==len(calls) and np.isfinite(calls).all()
    output={"baseline":calls[:,0].copy()}
    for arm in ARMS[1:]:
        fname="true_shape" if arm=="true_weights_phase_input" else arm
        with np.load(data/HERE.name/(fname+".npz")) as a:
            x=design(m[valid],arm)
            z=((x-a["mu"])/a["std"]) @ a["beta"] + a["bias"]
        s=calls[:,0].copy()
        s[valid]+=.5*np.clip(z,-3.,3.)
        assert np.array_equal(s[~valid],calls[~valid,0])
        output[arm]=s
    return output,valid,calls[:,1:]

def marked(scores,valid,coords,refs,aff,inv):
    out={}
    for name,vals in scores.items():
        order=np.argsort(-vals,kind="stable")
        calls=np.column_stack((vals[order],coords[order]))
        records=mark(calls,refs,aff,inv)
        assert np.array_equal(vals[order],[r[0] for r in records])
        out[name]=[(s,k,bool(ok)) for (s,k),ok in zip(records,valid[order])]
    return out

def calibrate(data):
    scan.geolibs()
    day=DAYS[0]
    _,entries,aff,inv=adapt.read_truth(day,data)
    r=retained(entries,data/"dense_polar_channels"/day)
    refs=[(k,p) for k,p,row,col in r if split(day,row,col)=="cal" and adapt.inside(row,col)]
    n=sum(k=="ship" for k,p in refs)
    area=get(POLAR/f"scan_{day}.json")["area_km2"]
    scores,valid,coords=score(data,day,"full")
    assert np.array_equal(coords,coords.astype(int))
    assert all(adapt.inside(r,c) and split(day,r,c)=="cal" for r,c in coords.astype(int))
    rows=marked(scores,valid,coords,refs,aff,inv)
    locks={};cal={}
    for arm,r in rows.items():
        cuts,_,_=perf([(s,k) for s,k,_ in r],n,area)
        locks[arm]=cuts
        cal[arm]=report(r,n,area,cuts)
    put(HERE/"thresholds.json",dict(only_calibration_day=day,area_km2=area,roles=Counter(k for k,_ in refs),locks=locks,
          published_two_day_baseline_locks=get(POLAR/"thresholds.json")["locks"]["aligned"]))
    put(HERE/"calibration.json",cal)

def evaluate(data):
    scan.geolibs()
    locks=get(HERE/"thresholds.json")["locks"]
    previous=get(PUBLIC/"dense_identity_heads/pooled.json")
    combined=defaultdict(lambda:defaultdict(list))
    numerators=defaultdict(Counter);area_total=Counter()
    for day in DAYS[1:]:
        sets,aff,inv=reference_sets(day,data)
        daily={}
        for scope in ("full_supported","external_supported"):
            refs,area=sets[scope]
            scores,valid,coords=score(data,day,"full" if scope=="full_supported" else "external")
            roles=Counter(k for k,_ in refs)
            numerators[scope].update(roles);area_total[scope]+=area
            rows=marked(scores,valid,coords,refs,aff,inv)
            daily[scope]=dict(roles=dict(roles),area_km2=area,models={})
            for arm,r in rows.items():
                combined[scope][arm].extend(r)
                daily[scope]["models"][arm]=report(r,roles["ship"],area,locks[arm])
        put(HERE/f"metrics_{day}.json",daily)
    pooled={}
    for scope,models in combined.items():
        area=area_total[scope];n=numerators[scope]["ship"]
        results={arm:report(r,n,area,locks[arm]) for arm,r in models.items()}
        assert results["baseline"]["ranking"]==previous[scope]["models"]["ordinary"]["ranking"]
        pooled[scope]=dict(roles=dict(numerators[scope]),area_km2=area,models=results,
               published_two_day_baseline_locked=previous[scope]["models"]["ordinary"]["locked"])
    assert pooled["full_supported"]["roles"]["ship"]==165
    put(HERE/"pooled.json",pooled)
    put(HERE/"verification.json",dict(all_returned_to_original_when_no_spectral_support=True,
        all_original_score_positions_unchanged=True,agrees_with_original_full_and_isolated_baseline_rankings=True,
        independent_one_to_one_role_checks="performed for every threshold and ordering",
        july_lock_sha256=hashlib.sha256((HERE/"thresholds.json").read_bytes()).hexdigest(),late_dates_used_for_model_choice=0))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path);p.add_argument("stage",choices=("train","evaluate"))
    args=p.parse_args()
    if args.stage=="train":identities(args.data);calibrate(args.data)
    else:evaluate(args.data)

