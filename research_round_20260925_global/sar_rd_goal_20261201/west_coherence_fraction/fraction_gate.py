"""Confirm native RD anchors using locally normalized coherent energy fractions."""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np

from measure_fraction import shares

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
for folder in ("echo_spatial_shape","echo_native_confirmation"):
    sys.path.insert(0,str(PUBLIC/folder))
import confirm_native as prior

from shape_stage import predict, train_gate
phase=prior.phase
ARMS=("contrast","true_fraction","reverse_fraction","incoherent_power")
ARCHIVE=PUBLIC/"native_confirm_error_strata"/"results.json"
spec=importlib.util.spec_from_file_location("earlier_nonship_study",ARCHIVE.with_name("audit.py"))
history_module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(history_module)


def readout(day, values, wide):
    calls,refs,area,aff,inv=values
    calls=calls[calls[:,0]>=wide]
    features=np.full((len(calls),3,2),np.nan)
    maxima=[]

    def observe(index, array):
        numbers,bound=shares(array)
        features[index]=numbers
        maxima.append(bound)

    returned,contrast,support,nominal,beam,info=phase.probe_calls(day,calls,observe=observe)
    np.testing.assert_array_equal(returned,calls)
    np.testing.assert_array_equal(np.isfinite(features).all(axis=(1,2)),support)
    info["maximum_fraction_at_any_sample"]=max(maxima,default=0.)
    return calls,refs,area,aff,inv,contrast,support,nominal,beam,features,info


def matrix(calls,contrast,measured,good,i):
    derived=measured[good,i-1,:] if i else np.zeros((int(good.sum()),2))
    return np.column_stack((calls[good,0],contrast[good,1],derived))


def stage_setup(data,project):
    scorer,old,first,_=prior.prepare(data,project)
    cache=data/HERE.name
    cache.mkdir(exist_ok=True)
    return scorer,old,first,cache


def calibrate(data,project):
    scorer,old,first,cache=stage_setup(data,project)
    import torch
    torch.set_num_threads(6)
    archive=prior.july.bootstrap(project)
    model,device=prior.july.weights(archive,data)
    day="20200724"
    values=prior.older_one(day,data,archive,model,device,old)
    rd,refs,area,aff,inv,contrast,ok,_,_,features,info=readout(day,values,first["wide"])
    assignment=np.asarray([k for _,k in scorer.mark(rd,refs,aff,inv)])
    keep_ship=ok&(assignment=="tp")
    legacy=phase.lock_cut(contrast[keep_ship,1])
    target=int((contrast[keep_ship,1]>=legacy).sum())
    selected=ok&np.isin(assignment,phase.KNOWN)
    y=assignment[selected]=="tp"
    fit={}
    aggregate={}
    for i,name in enumerate(ARMS):
        p=matrix(rd,contrast,features,selected,i)
        params=train_gate(p,y)
        score=predict(p,params)
        threshold=float(np.sort(score[y])[-target])
        fit[name]=dict(params,cutoff=threshold)
        aggregate[name]=dict(iterations=params["iterations"],matched_ship_kept=int((score[y]>=threshold).sum()),
                             explicit_nonship_kept=int((score[~y]>=threshold).sum()))
    prior.save(cache/"ordinary_fits.json",dict(legacy=legacy,fit=fit,route=first))
    prior.save(HERE/"calibration.json",dict(day=day,fit_input_count=4,physical=info,
        roles=Counter(assignment[selected]),target_ship_kept=target,late_days_used_for_training=False,models=aggregate))
    print(day,info,aggregate,flush=True)


def measurements(s,day,raw,first,state,history):
    calls,refs,area,aff,inv,contrast,valid,nominal,beam,mf,qa=readout(day,raw,first["wide"])
    service,earlier,_=history
    points=np.asarray([p for _,p,_ in service.xyz(calls,inv,aff)])
    veto=service.veto(earlier,points)
    strata=history_module.classify_history(earlier,points,veto)
    without=strata==0
    legacy=(~valid)|(contrast[:,1]>=state["legacy"])
    final={}
    daily={}
    for group,level in first.items():
        active=calls[:,0]>=level
        supported=active&valid
        rows={"phase":s.mark(calls[active&legacy],refs,aff,inv),
              "two_days":s.mark(calls[active&legacy&~veto["two_dates"]],refs,aff,inv)}
        labels=np.full(len(calls),"",dtype="<U18")
        labels[active]=[k for _,k in s.mark(calls[active],refs,aff,inv)]
        known=supported&without&np.isin(labels,phase.KNOWN)
        match=phase.pairs(labels,known,beam,calls[:,0])
        diagnostics={}
        for i,arm in enumerate(ARMS):
            model=state["fit"][arm]
            score=predict(matrix(calls,contrast,mf,supported,i),model)
            same=legacy.copy()
            accept=score>=model["cutoff"]
            same[supported]=accept
            gated=legacy.copy()
            gates=np.flatnonzero(supported)
            gated[gates[without[gates]]]=accept[without[gates]]
            rows[arm]=s.mark(calls[active&same],refs,aff,inv)
            rows["outside_"+arm]=s.mark(calls[active&gated&~veto["two_dates"]],refs,aff,inv)
            reference=np.full(len(calls),np.nan)
            reference[supported]=score
            dx=reference[match[:,0]]-reference[match[:,1]]
            diagnostics[arm]=dict(auc=phase.auc(labels[known]=="tp",reference[known]),
                                  correct=int((dx>0).sum()),ties=int((dx==0).sum()))
        n=sum(k=="ship" for k,_ in refs)
        final[group]=(n,area,rows,{})
        daily[group]=dict(anchors=int(active.sum()),complete=int(supported.sum()),
             no_earlier_record_complete=int((supported&without).sum()),nominal=int((supported&nominal).sum()),
             roles_without_history=Counter(labels[known]),no_record_pairs=len(match),conditional_no_records=diagnostics,
             fixed={k:dict(Counter(kind for _,kind in table)) for k,table in rows.items()})
    return final,daily,qa


def evaluate(data,project):
    scorer,_,first,cache=stage_setup(data,project)
    personal=cache/"ordinary_fits.json"
    lock=HERE/"calibration.json"
    old_locks=[hashlib.sha256(f.read_bytes()).hexdigest() for f in (personal,lock)]
    state=prior.get(personal)
    assert state["route"]==first
    old=prior.get(ARCHIVE)
    original=prior.get(PUBLIC/"echo_native_confirmation"/"results.json")
    history=history_module.older_catalogue()
    results=defaultdict(dict)
    daily={}
    for day in prior.DAYS:
        daily[day]={}
        for scope,values in prior.mask_banks(day,data):
            rows,info,physical=measurements(scorer,day,values,first,state,history)
            daily[day][scope]=dict(groups=info,physical=physical)
            results[scope][day]=rows
            for group in first:
                assert info[group]["fixed"]["phase"]==original["daily"][day][scope][group]["fixed_old_first_stage"]["gate_phase256"]
            assert info["compact"]["fixed"]["two_days"]==old["days"][day][scope]["earlier_catalogue_veto"]["two_dates"]["locked"]["full_gate_alarms"]["breakdown"]
        print(day,daily[day]["full"]["groups"]["compact"]["fixed"],flush=True)
    pooled={}
    for scope,segments in results.items():
        exposure,all_scores=prior.aggregate_marks(segments)
        pooled[scope]={}
        for group,arms in all_scores.items():
            n,area=exposure[group]
            full={}
            for name,rows in arms.items():
                score=scorer.summaries(rows,n,area,{})
                score["fixed"]=dict(Counter(k for _,k in rows))
                full[name]=score
            pooled[scope][group]=dict(n_ship=n,area_km2=area,arms=full)
    assert old_locks==[hashlib.sha256(f.read_bytes()).hexdigest() for f in (personal,lock)]
    prior.save(HERE/"results.json",dict(calibration_sha256=old_locks[1],daily=daily,pooled=pooled,
                   formal_confirmation_scored=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("calibrate","evaluate"))
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    a=p.parse_args()
    (calibrate if a.stage=="calibrate" else evaluate)(a.data,a.project)
