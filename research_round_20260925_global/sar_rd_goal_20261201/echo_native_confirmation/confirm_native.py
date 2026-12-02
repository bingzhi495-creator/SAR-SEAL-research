"""Confirm fixed native RD route anchors from measured echo contrast and early supervision."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
for folder in ("west_echo_only_route","july_echo_calibration","echo_focus_guard"):
    sys.path.insert(0,str(PUBLIC/folder))
import calibrate as july
import confirm as phase
import review_echo as echo

DAYS=phase.DATES[1:]
ARMS=phase.ARMS
AUX=PUBLIC/"july_echo_calibration"/"results.json"
PAIR=PUBLIC/"paired_dense_teacher"/"thresholds.json"
GROUPS=("compact","wide")
REGIMES=("base",*(f"gate_{a}" for a in ARMS),*(f"fit_{a}" for a in ARMS))


def get(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")


def fitted(rd, observations, y):
    center=float(np.median(observations))
    p,q=np.quantile(observations,[.25,.75])
    scale=float(max(q-p,1.))
    z=np.clip((observations-center)/scale,-3.,3.)
    assert y.any() and (~y).any()
    weights=np.where(y,.5/y.sum(),.5/(~y).sum())

    def loss(par):
        b,gain=par
        scores=rd+b+gain*z
        error=(expit(scores)-y)*weights
        return (float(np.dot(np.logaddexp(0,scores)-y*scores,weights)+.04*gain**2),
                np.array([error.sum(),error@z+.08*gain]))

    solved=minimize(loss,[0.,0.],bounds=[(None,None),(0.,1.5)],jac=True,
                    method="L-BFGS-B",options={"ftol":1e-12})
    assert solved.success
    return dict(center=center,scale=scale,gain=float(solved.x[1]),converged=True)


def corrected(calls, feature, support, fit):
    out=calls.copy()
    z=np.clip((feature[support]-fit["center"])/fit["scale"],-3.,3.)
    out[support,0]+=fit["gain"]*z
    np.testing.assert_array_equal(out[~support],calls[~support])
    order=np.argsort(-out[:,0],kind="stable")
    return out[order]


def older_one(day, data, source, networks, device, thresholds):
    from shapely.prepared import prep
    from affine import Affine
    from score_ground import reference_by_product

    result,_,details=july.day_result(day,data,source,networks,device,thresholds)
    rd,_,_,mask,_=details["rd_only_mask"]
    _,cover,_,water,props,grid,_,forward,inverse=source.scan.geometry(day)
    aff=grid*Affine.scale(2)
    product=props["product"]
    catalogue=reference_by_product(cover/"source.csv",{product:prep(water)})[product]
    refs,_=july.ground_refs(catalogue,forward,aff,mask,source.scan.CHUNK)
    area=result["regimes"]["rd_only_mask"]["sea_cells"]*.0004
    return rd,refs,area,aff,inverse


def mask_banks(day,data):
    catalogue,loc,aff,inv=echo.reference_positions(day)
    with np.load(data/"west_echo_only_route"/f"{day}_echo.npz",allow_pickle=False) as raw:
        for scope in ("full","sub"):
            mask=raw[f"{scope}_mask"]
            refs=echo.reference_set(catalogue,echo.bits(mask,loc))
            yield scope,(raw[scope],refs,int(mask.sum())*.0004,aff,inv)


def measurements(day,calls,measure):
    if not measure:
        n=len(calls)
        return np.full((n,len(ARMS)),np.nan),np.zeros(n,bool),np.zeros(n,bool),np.full(n,-1),dict(unmeasured_fallback=n)
    result,features,support,nominal,beams,info=phase.probe_calls(day,calls)
    np.testing.assert_array_equal(calls,result)
    assert (nominal<=support).all()
    return features,support,nominal,beams,info


def raw_entry(day,values,first,measure):
    rd,refs,area,aff,inv=values
    rd=rd[rd[:,0]>=first["wide"]]
    features,support,nominal,beams,info=measurements(day,rd,measure)
    return rd,refs,area,aff,inv,features,support,nominal,beams,info


def fit_early(entry, scorer):
    rd,refs,_,aff,inv,x,support,_,_,info=entry
    rows=scorer.mark(rd,refs,aff,inv)
    roles=np.asarray([kind for _,kind in rows])
    known=support&np.isin(roles,phase.KNOWN)
    assert known.sum()>=15
    tags=roles[known]=="tp"
    fit={}
    for i,arm in enumerate(ARMS):
        fit[arm]=fitted(rd[known,0],x[known,i],tags)
        fit[arm]["gate"]=phase.lock_cut(x[support&(roles=="tp"),i])
    count=Counter(roles[known])
    return fit,dict(used_day="20200724",known_roles=count,same_aperture_support=info,
                    optimizations=len(fit),features_each=1,rd_coefficient_fixed=1.,fallback_unchanged=True,
                    gains_at_lower_bound=sum(model["gain"]==0 for model in fit.values()),
                    gains_at_upper_bound=sum(model["gain"]==1.5 for model in fit.values()))


def evaluate_group(entry, cutoff, fit, scorer):
    rd,refs,area,aff,inv,x,use,nominal,beams,_=entry
    keep=rd[:,0]>=cutoff
    calls=rd[keep]
    x,use,nominal,beams=x[keep],use[keep],nominal[keep],beams[keep]
    baseline=scorer.mark(calls,refs,aff,inv)
    roles=np.array([k for _,k in baseline])
    rows={"base":baseline}
    for i,arm in enumerate(ARMS):
        m=fit[arm]
        gate=(~use)|(x[:,i]>=m["gate"])
        rows[f"gate_{arm}"]=scorer.mark(calls[gate],refs,aff,inv)
        values=corrected(calls,x[:,i],use,m)
        rows[f"fit_{arm}"]=scorer.mark(values,refs,aff,inv)
    n=sum(k=="ship" for k,_ in refs)
    diag=dict(anchors=len(calls),complete=int(use.sum()),nominal=int(nominal.sum()),
              measured_role_counts=Counter(roles[use]),
              known_pairs=phase.diagnostics(calls,x,roles,beams,use))
    return n,area,rows,diag


def sorted_marks(x):
    return sorted(x,key=lambda v:-v[0])


def aggregate_marks(records):
    totals=defaultdict(lambda:defaultdict(list))
    extent={}
    for _,groups in records.items():
        for group,(n,area,rows,_) in groups.items():
            s=extent.setdefault(group,[0,0.])
            s[0]+=n
            s[1]+=area
            for k,v in rows.items():
                totals[group][k].extend(v)
    return extent,{g:{k:sorted_marks(v) for k,v in arms.items()} for g,arms in totals.items()}


def point(rows,n,area,min_ships):
    from score_ground import metrics
    count=Counter()
    for i,(s,role) in enumerate(rows):
        count[role]+=1
        group_end=i+1==len(rows) or rows[i+1][0]!=s
        if group_end and count["tp"]>=min_ships:
            return metrics(count,n,area,s)
    return None


def prepare(data,project):
    echo.prior_route.setup(project)
    s=echo.prior_route.SCORE
    old=get(PAIR)["locks"]["ordinary"]
    first={"compact":get(AUX)["center_route_cut"],"wide":old["cal_recall80"]}
    assert first["compact"]>=first["wide"]
    cache=data/HERE.name
    cache.mkdir(exist_ok=True)
    return s,old,first,cache


def calibration(data,project):
    s,old,first,cache=prepare(data,project)
    source=july.bootstrap(project)
    import torch
    torch.set_num_threads(6)
    networks,device=july.weights(source,data)
    entries={}
    for day in ("20200719","20200724"):
        values=older_one(day,data,source,networks,device,old)
        entries[day]=raw_entry(day,values,first,day=="20200724")
    fit,fit_info=fit_early(entries["20200724"],s)
    both={day:{g:evaluate_group(e,v,fit,s) for g,v in first.items()} for day,e in entries.items()}
    extent,pooled=aggregate_marks(both)
    locks={}
    for group,arms in pooled.items():
        n,area=extent[group]
        assert n==88
        locks[group]={k:s.perf(rows,n,area)[0] for k,rows in arms.items()}
    assert locks["wide"]["base"]["cal_recall80"]==old["cal_recall80"]
    lock=dict(raw_route_cuts=first,confirmation_score_cutoffs=locks,july_observations=fit_info,
              scope={g:dict(ref_ships=n,area_km2=a,diagnostics={d:v[g][3] for d,v in both.items()})
                     for g,(n,a) in extent.items()})
    save(cache/"fitted_internal.json",fit)
    save(HERE/"calibration.json",lock)
    print("July frozen",fit_info,flush=True)


def evaluate(data,project):
    s,old,first,cache=prepare(data,project)
    lock_path=HERE/"calibration.json"
    state=cache/"fitted_internal.json"
    lock_digest=hashlib.sha256(lock_path.read_bytes()).hexdigest()
    fit_digest=hashlib.sha256(state.read_bytes()).hexdigest()
    lock=get(lock_path)
    fit=get(state)
    assert first==lock["raw_route_cuts"]
    reports={}
    full=defaultdict(dict)
    for day in DAYS:
        reports[day]={}
        for scope,values in mask_banks(day,data):
            e=raw_entry(day,values,first,True)
            groups={g:evaluate_group(e,v,fit,s) for g,v in first.items()}
            full[scope][day]=groups
            reports[day][scope]={g:dict(n_ship=n,area_km2=a,candidate=info,
                  fixed_old_first_stage={k:dict(Counter(kind for _,kind in rr)) for k,rr in rows.items()})
                  for g,(n,a,rows,info) in groups.items()}
        print(day,{g:q["fixed_old_first_stage"] for g,q in reports[day]["full"].items()},flush=True)
    output={}
    benchmark=get(PUBLIC/"west_echo_only_route"/"results.json")
    for scope,recs in full.items():
        extent,pooled=aggregate_marks(recs)
        output[scope]={}
        for group,arms in pooled.items():
            n,area=extent[group]
            cases={}
            for name,rows in arms.items():
                used={k:v for k,v in lock["confirmation_score_cutoffs"][group][name].items()}
                if name.startswith("fit_"):
                    # Report the extension's old score threshold in addition to its own July locks.
                    used["original_rd_recall80"]=old["cal_recall80"]
                recorded=s.summaries(rows,n,area,used)
                recorded["all_outputs"]=dict(Counter(k for _,k in rows))
                if scope=="full":
                    recorded["posthoc_132"]=point(rows,n,area,132)
                cases[name]=recorded
            total_anchors=sum(reports[day][scope][group]["candidate"]["anchors"] for day in DAYS)
            output[scope][group]=dict(reference_ships=n,area_km2=area,anchors=total_anchors,arms=cases)
        wide=output[scope]["wide"]["arms"]["base"]["all_outputs"]
        previous=benchmark["pooled"][scope]["metrics"]["echo"]["locked"]["cal_recall80"]["breakdown"]
        assert wide==previous
    assert output["full"]["compact"]["anchors"]==624
    assert hashlib.sha256(lock_path.read_bytes()).hexdigest()==lock_digest
    assert hashlib.sha256(state.read_bytes()).hexdigest()==fit_digest
    save(HERE/"results.json",dict(july_lock_sha256=lock_digest,pooled=output,daily=reports,actual_raw_echo=True,
                                  no_focused_image_used=True,formal_confirmation_scored=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("calibrate","evaluate"))
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    a=p.parse_args()
    (calibration if a.stage=="calibrate" else evaluate)(a.data,a.project)
