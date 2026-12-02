"""Lock a small local morphology gate on July, then replay all echo-only search areas."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from patches import HERE, PUBLIC, base, patches, phase

ARMS=("contrast","true_shape","reverse_shape","incoherent_shape","radial_shuffle")
LABEL=PUBLIC/"echo_native_confirmation"/"results.json"


def enrich(day,entry):
    rd,_,_,_,_,physical,support,_,_,_=entry
    z,available,checks=patches(day,rd,support,physical)
    assert not (available&~support).any()
    return entry,z,available,checks


def inputs(rd, contrast, z, i, available):
    local=np.zeros((int(available.sum()),5)) if i==0 else z[available,i-1]
    return np.column_stack((rd[available,0],contrast[available],local))


def train_gate(x,y,*,weights=None, pairs=None, scale_reference=None):
    reference=x if scale_reference is None else scale_reference
    center=np.median(reference,axis=0)
    q1,q3=np.quantile(reference,[.25,.75],axis=0)
    scale=np.maximum(q3-q1,.05)
    normalized=np.clip((x-center)/scale,-4,4)
    if pairs is not None:
        ship,nonship=pairs.T
        assert len(pairs) and y[ship].all() and not y[nonship].any()
        differences=normalized[ship]-normalized[nonship]
        normalized=np.concatenate((differences,-differences))
        y=np.repeat([True,False],len(pairs))
    if weights is None:
        weights=np.where(y,.5/y.sum(),.5/(~y).sum())
    assert weights.shape==y.shape and (weights>=0).all() and np.isclose(weights.sum(),1.)

    def loss(theta):
        b, *coeffs=theta
        w=np.asarray(coeffs)
        logit=normalized@w+b
        err=(expit(logit)-y)*weights
        return (float(weights@(np.logaddexp(0,logit)-y*logit)+.10*(w@w)),
                np.r_[err.sum(), normalized.T@err+.20*w])

    r=minimize(loss,np.zeros(x.shape[1]+1),jac=True,method="L-BFGS-B",
               options={"ftol":1e-12,"maxiter":120})
    assert r.success
    return dict(center=center.tolist(),scale=scale.tolist(),params=r.x.tolist(),iterations=r.nit)


def predict(x,model):
    y=np.clip((x-model["center"])/model["scale"],-4,4)
    b,*w=model["params"]
    return y@np.asarray(w)+b


def calibrate(data,project,*,directory=HERE,arms=ARMS,measure=enrich,design=inputs):
    s,old,first,_=base.prepare(data,project)
    cache=data/directory.name
    cache.mkdir(exist_ok=True)
    import torch
    torch.set_num_threads(6)
    source=base.july.bootstrap(project)
    networks,device=base.july.weights(source,data)
    day="20200724"
    values=base.older_one(day,data,source,networks,device,old)
    measured=base.raw_entry(day,values,first,True)
    legacy_fit,legacy_counts=base.fit_early(measured,s)
    legacy=legacy_fit["phase256"]["gate"]
    entry,z,available,checks=measure(day,measured)
    rd,refs,area,aff,inv,x,support,_,_,_=entry
    roles=np.asarray([k for _,k in s.mark(rd,refs,aff,inv)])
    old_pass=(~support)|(x[:,1]>=legacy)
    admitted=available&np.isin(roles,phase.KNOWN)
    y=roles[admitted]=="tp"
    target=int((available&old_pass&(roles=="tp")).sum())
    assert 0<target<=y.sum() and (~y).any()
    learned={}
    details={}
    for i,arm in enumerate(arms):
        matrix=design(rd,x[:,1],z,i,admitted)
        model=train_gate(matrix,y)
        score=predict(matrix,model)
        cut=float(np.sort(score[y])[-target])
        model["cutoff"]=cut
        learned[arm]=model
        details[arm]=dict(iterations=model["iterations"],target=target,kept_ship=int((score[y]>=cut).sum()),
                          kept_explicit_nonship=int((score[~y]>=cut).sum()))
    data_out=dict(used_date=day,shared_fitted_inputs=matrix.shape[1],
        reference_ships=sum(k=="ship" for k,_ in refs),area_km2=area,
        earlier_confirmation=legacy_counts,measurement=checks,
        complete_case_explicit_reference_roles=Counter(roles[admitted]),
        late_dates_used_for_fit=False,branches=details)
    base.save(cache/"shape_parameters.json",dict(legacy=legacy,branches=learned,route=first))
    base.save(directory/"calibration.json",data_out)
    print(data_out,flush=True)


def outcomes(s,day,values,first,state,arms,measure,design):
    e,z,available,checks=measure(day,base.raw_entry(day,values,first,True))
    rd,refs,area,aff,inv,x,support,_,beams,_=e
    legacy=(~support)|(x[:,1]>=state["legacy"])
    rows={}
    report={}
    for group,level in first.items():
        eligible=rd[:,0]>=level
        common=available&eligible
        n=sum(k=="ship" for k,_ in refs)
        result={"base":s.mark(rd[eligible],refs,aff,inv),
                "legacy":s.mark(rd[eligible&legacy],refs,aff,inv)}
        roles=np.asarray([k for _,k in result["base"]])
        known=common.copy()
        known[eligible]&=np.isin(roles,phase.KNOWN)
        baseline=np.zeros(len(rd),dtype="<U18")
        baseline[eligible]=roles
        pairs=phase.pairs(baseline,known,beams,rd[:,0])
        joint={}
        for i,arm in enumerate(arms):
            model=state["branches"][arm]
            v=predict(design(rd,x[:,1],z,i,common),model)
            passed=legacy.copy()
            passed[common]=v>=model["cutoff"]
            result[arm]=s.mark(rd[eligible&passed],refs,aff,inv)
            lookup=np.full(len(rd),np.nan)
            lookup[common]=v
            lab=baseline[known]=="tp"
            delta=lookup[pairs[:,0]]-lookup[pairs[:,1]]
            joint[arm]=dict(auc_known=phase.auc(lab,lookup[known]),paired_wins=int((delta>0).sum()))
        rows[group]=(n,area,result,{})
        report[group]=dict(anchors=int(eligible.sum()),complete_81=int(common.sum()),
             measurement_wide=checks,matched_pairs=len(pairs),matched=joint,
             fixed_roles={a:dict(Counter(k for _,k in v)) for a,v in result.items()})
    return rows,report


def evaluate(data,project,*,directory=HERE,arms=ARMS,measure=enrich,design=inputs):
    s,_,first,_=base.prepare(data,project)
    cache=data/directory.name
    local=cache/"shape_parameters.json"
    lock=directory/"calibration.json"
    check0=hashlib.sha256(local.read_bytes()).hexdigest()
    check1=hashlib.sha256(lock.read_bytes()).hexdigest()
    state=base.get(local)
    assert state["route"]==first
    keep=defaultdict(dict)
    reports={}
    prior=base.get(LABEL)
    for day in base.DAYS:
        reports[day]={}
        for scope,values in base.mask_banks(day,data):
            keep[scope][day],reports[day][scope]=outcomes(s,day,values,first,state,arms,measure,design)
            for group in first:
                old=prior["daily"][day][scope][group]["fixed_old_first_stage"]["gate_phase256"]
                assert reports[day][scope][group]["fixed_roles"]["legacy"]==old
        print(day,reports[day]["full"]["compact"]["fixed_roles"],flush=True)
    combined={}
    for scope,all_days in keep.items():
        amounts,models=base.aggregate_marks(all_days)
        combined[scope]={}
        for group,series in models.items():
            n,area=amounts[group]
            ranks={}
            for arm,rows in series.items():
                summary=s.summaries(rows,n,area,{})
                summary["all_kept"]=dict(Counter(k for _,k in rows))
                ranks[arm]=summary
            combined[scope][group]=dict(reference_ships=n,area_km2=area,values=ranks)
    assert hashlib.sha256(local.read_bytes()).hexdigest()==check0
    assert hashlib.sha256(lock.read_bytes()).hexdigest()==check1
    base.save(directory/"results.json",dict(calibration_sha256=check1,daily=reports,pooled=combined,
                   none_of_formal_confirmation_scored=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("calibrate","evaluate"))
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    a=p.parse_args()
    (calibrate if a.stage=="calibrate" else evaluate)(a.data,a.project)
