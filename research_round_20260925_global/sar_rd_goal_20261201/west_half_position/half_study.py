"""Train July-only half-position confirmation and replay fixed, native RD search windows."""
import argparse
from collections import Counter,defaultdict
import hashlib
from pathlib import Path

import numpy as np

from half_maps import HERE, PUBLIC, base, patches, phase, render, summarize
from shape_stage import predict,train_gate

ARMS=("half_brightness","true_position","rotated_position","opposite_position","reverse_phase_position")


def start(data,project):
    scorer,old,first,_=base.prepare(data,project)
    cache=data/HERE.name
    cache.mkdir(exist_ok=True)
    return scorer,old,first,cache


def gather(day,raw,first):
    entry=base.raw_entry(day,raw,first,True)
    rd,_,_,_,_,x,support,_,_,_=entry
    z,ok,qa=patches(day,rd,support,x,render=render,summarize=summarize,feature_shape=(14,))
    return entry,z,ok,qa


def matrix(rd,x,z,ok,i):
    extra=z[ok,2+2*(i-1):4+2*(i-1)] if i else np.zeros((int(ok.sum()),2))
    return np.column_stack((rd[ok,0],x[ok,1],z[ok,:2],extra))


def calibrate(data,project):
    scorer,old,first,cache=start(data,project)
    import torch
    torch.set_num_threads(6)
    modules=base.july.bootstrap(project)
    weights,device=base.july.weights(modules,data)
    day="20200724"
    raw=base.older_one(day,data,modules,weights,device,old)
    entry,z,ok,qa=gather(day,raw,first)
    rd,refs,area,aff,inv,x,support,_,_,_=entry
    kinds=np.asarray([v for _,v in scorer.mark(rd,refs,aff,inv)])
    selected=ok&np.isin(kinds,phase.KNOWN)
    y=kinds[selected]=="tp"
    old_cut=phase.lock_cut(x[support&(kinds=="tp"),1])
    target=int((ok&(kinds=="tp")&(x[:,1]>=old_cut)).sum())
    assert 0<target<=y.sum() and (~y).any()
    fits,locked={},{}
    for i,name in enumerate(ARMS):
        features=matrix(rd,x,z,selected,i)
        fit=train_gate(features,y)
        rank=predict(features,fit)
        cutoff=float(np.sort(rank[y])[-target])
        fits[name]=dict(fit,cutoff=cutoff)
        locked[name]=dict(known_ships=int((rank[y]>=cutoff).sum()),
                          known_explicit_nonship=int((rank[~y]>=cutoff).sum()))
    base.save(cache/"half_gate.json",dict(route=first,original_gate=old_cut,fits=fits))
    base.save(HERE/"calibration.json",dict(domain=day,measured=qa,known_roles=Counter(kinds[selected]),
                gate_preserves_at_least_known_ships=target,threshold_only_from_july=True,
                same_capacity_columns=6,fixed=locked))
    print(day,qa,Counter(kinds[selected]),locked,flush=True)


def relocation(calls,z,measure,water):
    agreement=measure.copy()
    agreement[measure]=(z[measure,10:12]==z[measure,12:14]).all(axis=1)
    query=np.flatnonzero(agreement)
    offsets=z[query,10:12].astype(int)
    destination=calls[query,1:].astype(int)+offsets
    admit=base.echo.bits(water,destination)&np.any(offsets!=0,axis=1)
    moved=calls.copy()
    moved[query[admit],1:]=destination[admit]
    np.testing.assert_array_equal(moved[:,0],calls[:,0])
    return moved,int(admit.sum())


def day_scope(scorer,day,raw,mask,first,state):
    e,z,ok,qa=gather(day,raw,first)
    rd,refs,area,aff,inv,x,support,_,beam,_=e
    legacy=(~support)|(x[:,1]>=state["original_gate"])
    shifted,_=relocation(rd,z,ok,mask)
    changed=np.any(shifted[:,1:]!=rd[:,1:],axis=1)
    both={}
    daily={}
    for group,threshold in first.items():
        a=rd[:,0]>=threshold
        common=a&ok
        baseline=scorer.mark(rd[a],refs,aff,inv)
        arms={"base":baseline,"legacy":scorer.mark(rd[a&legacy],refs,aff,inv),
              "agreed_peak_relocate":scorer.mark(shifted[a&legacy],refs,aff,inv)}
        kinds=np.full(len(rd),"",dtype="<U18")
        kinds[a]=[k for _,k in baseline]
        known=common&np.isin(kinds,phase.KNOWN)
        matching=phase.pairs(kinds,known,beam,rd[:,0])
        ranks={}
        for i,name in enumerate(ARMS):
            m=state["fits"][name]
            logits=predict(matrix(rd,x,z,common,i),m)
            decision=legacy.copy()
            decision[common]=logits>=m["cutoff"]
            arms[name]=scorer.mark(rd[a&decision],refs,aff,inv)
            values=np.full(len(rd),np.nan)
            values[common]=logits
            delta=values[matching[:,0]]-values[matching[:,1]]
            ranks[name]=dict(auc=phase.auc(kinds[known]=="tp",values[known]),
                             wins=int((delta>0).sum()))
        cf=z[common]
        displacement=20*np.linalg.norm(cf[:,10:12]-cf[:,12:14],axis=1)
        pos_equal=int((displacement==0).sum())
        both[group]=(sum(k=="ship" for k,_ in refs),area,arms,{})
        daily[group]=dict(anchors=int(a.sum()),common_81=int(common.sum()),equal_positions=pos_equal,
             center_halves_unchanged_by_rotation=int((cf[:,10:14]==0).all(axis=1).sum()),
             median_peak_distance_m=float(np.median(displacement)) if len(cf) else None,
             moved_after_legacy_gate=int((a&legacy&changed).sum()),known_pairs=len(matching),known_rank=ranks,
             fixed={m:dict(Counter(k for _,k in rows)) for m,rows in arms.items()})
        assert len(arms["agreed_peak_relocate"])==len(arms["legacy"])
    return both,dict(groups=daily,measurement=qa)


def evaluate(data,project):
    scorer,_,first,cache=start(data,project)
    paths=(HERE/"calibration.json",cache/"half_gate.json")
    hashes=[hashlib.sha256(x.read_bytes()).hexdigest() for x in paths]
    state=base.get(paths[1])
    assert state["route"]==first
    expected=base.get(PUBLIC/"echo_native_confirmation"/"results.json")
    daily={}
    all_days=defaultdict(dict)
    for day in base.DAYS:
        daily[day]={}
        with np.load(data/"west_echo_only_route"/f"{day}_echo.npz",allow_pickle=False) as raw:
            for scope,values in base.mask_banks(day,data):
                by_group,stats=day_scope(scorer,day,values,raw[f"{scope}_mask"],first,state)
                for group,record in stats["groups"].items():
                    assert record["fixed"]["legacy"]==expected["daily"][day][scope][group]["fixed_old_first_stage"]["gate_phase256"]
                all_days[scope][day]=by_group
                daily[day][scope]=stats
        print(day,daily[day]["full"]["groups"]["compact"]["fixed"],flush=True)
    pooled={}
    for scope,results in all_days.items():
        sizes,marks=base.aggregate_marks(results)
        pooled[scope]={}
        for group,models in marks.items():
            n,a=sizes[group]
            summary={}
            for name,rows in models.items():
                q=scorer.summaries(rows,n,a,{})
                q["fixed"]=dict(Counter(k for _,k in rows))
                summary[name]=q
            pooled[scope][group]=dict(reference_ships=n,area_km2=a,arms=summary)
    assert hashes==[hashlib.sha256(x.read_bytes()).hexdigest() for x in paths]
    base.save(HERE/"results.json",dict(july_calibration_sha256=hashes[0],
                 late=daily,pooled=pooled,formal_confirmation_scored=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("calibrate","evaluate"))
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    args=p.parse_args()
    (calibrate if args.stage=="calibrate" else evaluate)(args.data,args.project)
