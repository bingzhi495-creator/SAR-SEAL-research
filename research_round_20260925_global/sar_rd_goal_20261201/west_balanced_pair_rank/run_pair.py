"""Lock July RD scores and replay the same two ordinary West development dates."""
import argparse
from hashlib import sha256
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.distance import cdist

from rank_loss import ARMS, coupling, fit

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
PARENT=PUBLIC/"west_rd_aperture_scale_coupling"
sys.path.insert(0,str(PARENT))
spec=importlib.util.spec_from_file_location("paired_aperture_reference",PARENT/"study.py")
parent=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=parent
spec.loader.exec_module(parent)
from paired_aperture_reference import (EARLY,LATE,SCOPES,MODES,RETRO,RD_CUT,EDGE,EXPECTED_TRAIN_AND_LOCK,
    audit,open_bank,labelled,references,sphere,scene,scene_for,two_dates,original,rank_inputs,points,
    earlier_score,choose,unique_at,save,designs)

ALL=("original","catalogue",*ARMS,*("catalogue_"+a for a in ARMS))
WIDTHS=(0.,.5,1.,2.)
SEED=7039


def patch_design(bank):
    return designs(bank.variables,np.zeros((len(bank.calls),4,4)))["local"]


def plans(base,coverage,geometry,labels,dates):
    weights={k:[] for k in ARMS}
    info={}
    for day in np.unique(dates):
        p=np.flatnonzero((dates==day)&(labels==1.))
        n=np.flatnonzero((dates==day)&(labels==-1.))
        if min(len(n),len(p))<2:
            continue
        diff=np.abs(base[p,None]-base[n][None])
        cover=np.abs(coverage[p,None]-coverage[n][None])
        square=(diff/.75)**2+(cover/.25)**2
        distance=cdist(geometry[p],geometry[n])
        perm=np.random.default_rng(np.random.SeedSequence([SEED,int(day)])).permutation(len(n))
        wrong=distance[:,perm]
        costs={"uniform":np.zeros_like(square),"score_matched":square,
               "nearby":square+(distance/12000.)**2,
               "placebo_location":square+(wrong/12000.)**2}
        info[day]={}
        for arm,cost in costs.items():
            q=coupling(cost.clip(0.,25.))
            weights[arm].append((p,n,q))
            info[day][arm]=dict(pair_comparisons=q.size,mean_true_distance_m=float(np.sum(q*distance)),
                    mean_raw_score_difference=float(np.sum(q*diff)),
                    mean_support_difference=float(np.sum(q*cover)),
                    effective_pairs=float(1./np.sum(q*q)),
                    max_role_marginal_error=float(max(np.abs(q.sum(axis=1)-1./len(p)).max(),
                                                        np.abs(q.sum(axis=0)-1./len(n)).max())))
    assert info
    return weights,info


def training(data,project):
    x,raw,support,grid,role,scene_id=[],[],[],[],[],[]
    observed={}
    for day in EARLY:
        bank=open_bank(data,project,day,"train")
        ids,kinds,_=labelled(data,project,day,bank.calls)
        used=bank.valid[ids] & (kinds>0)
        admitted=ids[used]
        legal=kinds[used]
        x.append(patch_design(bank)[admitted])
        raw.append(bank.calls[admitted,0]-RD_CUT)
        support.append(bank.variables[admitted,1])
        grid.append(20.*bank.calls[admitted,1:])
        role.append(np.where(legal==2,1.,-1.))
        scene_id+= [day]*len(legal)
        observed[day]=dict(ships=int((legal==2).sum()),nonships=int((legal==1).sum()),
                           weak_used=0,features=19)
    x,raw,support,grid,role=[np.concatenate(a) for a in (x,raw,support,grid,role)]
    weights,pairdata=plans(raw,support,grid,role,np.asarray(scene_id))
    w,diagnostics={},{}
    for arm in ARMS:
        w[arm],record=fit(x,raw,role,weights[arm])
        diagnostics[arm]={**record,"coefficients_sha256":sha256(w[arm].astype("<f8").tobytes()).hexdigest()}
    return w,dict(training_examples=observed,pairing=pairdata,fit=diagnostics)


def registered_frame(data,project,day,scope):
    bank=open_bank(data,project,day,scope)
    if day in EARLY:
        truth,grid=references(project,data,day)
        place=sphere(bank.calls,grid)
        graph,_=scene(bank.calls,place,truth)
    else:
        origin=audit.origin(data,day,original(data,day,"full"))
        truth=audit.references(project,data,day,origin)[scope]
        graph=scene_for(bank.calls,truth,origin)
    return bank,patch_design(bank),graph,two_dates(project,graph.positions)


def predictions(frame,w):
    bank,x,_,_=frame
    result={}
    for k,b in w.items():
        adjust=np.zeros(len(bank.calls))
        adjust[bank.valid]=np.tanh(x[bank.valid]@b)
        result[k]=adjust
    return result


def emit(frame,adjusted,arm,width):
    bank,_,graph,history=frame
    rows=bank.calls
    if width:
        name=arm.removeprefix("catalogue_")
        rows=rows.copy()
        rows[:,0]+=width*adjusted[name]
    if arm.startswith("catalogue"):
        rows=rows[~history]
    return graph.mark(rows)


def lock_points(data,project,file):
    weights,info=training(data,project)
    n,area=EXPECTED_TRAIN_AND_LOCK
    frames={d:registered_frame(data,project,d,"full") for d in EARLY}
    assert sum(len(f[2].ship_ids) for f in frames.values())==n
    corr={d:predictions(f,weights) for d,f in frames.items()}
    decisions={}
    conditions={}
    for a in ALL:
        candidates=(0.,) if a in ("original","catalogue") else WIDTHS
        attempts=[]
        for limit in candidates:
            m=rank_inputs({d:emit(f,corr[d],a,limit) for d,f in frames.items()})
            attempts.append(dict(strength=limit,**points(m,n,area,MODES)))
        conditions[a]=attempts
        decisions[a]={k:choose(attempts,k) for k in MODES}
    old=audit.read(EDGE/"lock.json")["locked"]
    assert all(decisions[k]==old[k] for k in ("original","catalogue"))
    save(file,dict(ships=n,area_km2=area,fit=info,selected=decisions,trials=conditions,
                   code_hashes={p:sha256((HERE/p).read_bytes()).hexdigest()
                                for p in ("rank_loss.py","run_pair.py","PROTOCOL_ZH.md")},
                   late_labels_seen_before_lock=False,formal_confirmation_scored=False))


def replay(data,project,lock,output):
    frozen=audit.read(lock)
    assert not frozen["late_labels_seen_before_lock"] and not frozen["formal_confirmation_scored"]
    assert all(sha256((HERE/p).read_bytes()).hexdigest()==sha for p,sha in frozen["code_hashes"].items())
    weights,info=training(data,project)
    assert info==frozen["fit"]
    old=audit.read(EDGE/"results.json")["scopes"]
    tested={}
    for scope,(area,n) in SCOPES.items():
        frames={d:registered_frame(data,project,d,scope) for d in LATE}
        assert sum(len(f[2].ship_ids) for f in frames.values())==n
        corr={d:predictions(f,weights) for d,f in frames.items()}
        out={}
        for a in ALL:
            def stored(w):
                return {d:emit(f,corr[d],a,w) for d,f in frames.items()}
            locked,strict={},{}
            for k,v in frozen["selected"][a].items():
                point=v["point"]
                t=None if point is None else point["threshold"]
                now=stored(v["strength"])
                ranked=rank_inputs(now)
                locked[k]=earlier_score.snapshot(ranked,t,n,area)
                strict[k]=sum(unique_at(frames[d][2],m,t) for d,m in now.items())
                if k=="cal_recall80":
                    retro=points(ranked,n,area,RETRO)
            equal=rank_inputs(stored(0. if a in ("original","catalogue") else 1.))
            out[a]=dict(locked=locked,unique_120m=strict,retrospective=retro,
                        fixed_one=points(equal,n,area,RETRO))
        for b in ("original","catalogue"):
            assert all(out[b][k]==old[scope]["methods"][b][k] for k in ("locked","retrospective"))
        coverage={d:dict(observed=int(f[0].valid.sum()),candidates=len(f[0].calls),
                         high_covered=int((f[0].valid & (f[0].calls[:,0]>=RD_CUT)).sum())) for d,f in frames.items()}
        tested[scope]=dict(ships=n,working_area_km2=area,area_budget=int(area//1000),coverage=coverage,methods=out)
    save(output,dict(locked_sha256=sha256(lock.read_bytes()).hexdigest(),scopes=tested,
                     requires_RD_only_for_model_inputs=True,formal_confirmation_scored=False))


def verify(data,project):
    with TemporaryDirectory(prefix="west_balanced_pair_replay_") as temporary:
        lock=Path(temporary)/"lock.json"
        score=Path(temporary)/"results.json"
        lock_points(data,project,lock)
        replay(data,project,lock,score)
        result={}
        for f in (lock,score):
            assert f.read_bytes()==(HERE/f.name).read_bytes()
            result[f.name]=sha256(f.read_bytes()).hexdigest()
        save(HERE/"verification.json",dict(byte_exact=result,original_baseline_exact=True,
                                            formal_confirmation_scored=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("lock","replay","verify"))
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    args=p.parse_args()
    lock=HERE/"lock.json"
    if args.phase=="lock":
        lock_points(args.data,args.project,lock)
    elif args.phase=="replay":
        replay(args.data,args.project,lock,HERE/"results.json")
    else:
        verify(args.data,args.project)

