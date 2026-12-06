"""Fit date-invariant bounded veto scores to real mixed-length VH pulse statistics."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
UPSTREAM = PUBLIC/"west_existing_gate_stack"
READER = PUBLIC/"west_short_vh_guard_iq_prediction"/"guard_iq.py"
LENGTHS = (64,32,16)
NAMES = ("lock.json","results.json")
FIT = ("pooled_true","robust_true","robust_shift")
ALL = FIT+("robust_true_64",)
SEEDS = (1729,2026,81173)
BATCH = 24
EXPOSURE = 300
WIDTH = (0.,.0625,.125,.25,.5,1.)
TEMPERATURE = .10


def pulse_statistics(raw):
    data = np.asarray(raw,dtype=np.complex128)
    n = data.shape[1]
    fft_count = 4*n
    whole = np.hanning(n)
    half = np.hanning(n//2)
    chunks = data.reshape((-1,2,n//2))
    whole_spec = abs(np.fft.fft(data*whole,n=fft_count))**2
    half_spec = abs(np.fft.fft(chunks*half,n=fft_count))**2
    whole_spec /= whole.sum()*(abs(data)**2 @ whole)[:,None]
    half_spec /= half.sum()*(abs(chunks)**2 @ half)[...,None]
    peak = half_spec.argmax(2)
    i = np.arange(len(data))
    r = half_spec[i,0,peak[:,1]]
    s = half_spec[i,1,peak[:,0]]
    p = half_spec[i,0,(peak[:,1]+n)%fft_count]
    q = half_spec[i,1,(peak[:,0]-n)%fft_count]
    common = (whole_spec.max(1),half_spec.max(2).min(1))
    return (np.column_stack((*common,np.minimum(r,s),np.sqrt(r*s))),
            np.column_stack((*common,np.minimum(p,q),np.sqrt(p*q))))


@lru_cache
def reader():
    return runpy.run_path(str(READER))


def readout(r, project, data, day, calls):
    count = len(calls)
    active = np.zeros(count,int)
    margin = np.full(count,-np.inf)
    designs = np.full((2,count,4),np.nan)
    if not count:
        return active, designs
    api = reader()
    xy,lon,lat,zone = api["ground_positions"](r,project,data,day,calls[:,1:].astype(int))
    src = api["BASE"].source_dir(project,day)
    for raw,geo,ids,row,center,x in api["chip_centers"](r,src,day,xy,lon,lat,zone):
        for n in LENGTHS:
            pulses = center[:,None]+np.arange(-n//2,n//2)
            room = np.minimum.reduce((row,511-row,pulses[:,0],len(raw)-1-pulses[:,-1],x,raw.shape[1]-1-x))
            good = ((pulses[:,0]>=0)&(pulses[:,-1]<len(raw))&(x>=0)&(x<raw.shape[1])
                    & ((active[ids]<n)|((active[ids]==n)&(room>margin[ids]))))
            ix = np.flatnonzero(good)
            ix = ix[geo.valid(pulses[ix],x[ix,None]).all(1)]
            clip = raw[pulses[ix],x[ix,None]]
            parts = clip.reshape((len(ix),2,n//2))
            observed = np.isfinite(clip).all(1) & (abs(parts[:,:,1:-1])>0).any(2).all(1)
            keep = ix[observed]
            if len(keep):
                designs[:,ids[keep]] = pulse_statistics(clip[observed])
                margin[ids[keep]] = room[keep]
                active[ids[keep]] = n
    if not np.array_equal(np.isfinite(designs).all((0,2)),active>0):
        raise ValueError("Inconsistent mixed pulse measurement")
    return active,designs


def matrix(calls, widths, statistics, cutoff):
    return np.column_stack((np.tanh((calls[:,0]-cutoff)/2.),
                            np.log2(widths/16.)/2.,statistics)).astype(np.float32)


def rooted_fit(r, project,data):
    raw,lengths,feats,ys,dates = [],[],[],[],[]
    coverage={}
    for i,day in enumerate(r.wind["EARLY"]):
        bank = r.engine.open_bank(data, project, day, "train")
        evaluated = r.engine.original(data,day,"full")
        assert not (set(map(tuple,bank.calls[:,1:])) & set(map(tuple,evaluated[:,1:])))
        labeled,roles,_ = r.engine.labelled(data,project,day,bank.calls)
        admitted = roles>0
        calls,labels = bank.calls[labeled[admitted]], roles[admitted]==2
        widths,cov = readout(r,project,data,day,calls)
        good=widths>0
        raw.append(calls[good]); lengths.append(widths[good]); feats.append(cov[:,good])
        ys.append(labels[good]); dates.append(np.full(good.sum(),i))
        coverage[day]=dict(known=int(len(calls)),known_ships=int(labels.sum()),
                           observed_by_pulses={n:[int(((widths==n)&labels).sum()),int(((widths==n)&~labels).sum())]
                                               for n in LENGTHS})
        print("training coverage",day,coverage[day],flush=True)
    widths=np.concatenate(lengths)
    line=np.vstack(raw)
    y=np.concatenate(ys)
    d=np.concatenate(dates)
    observed=np.concatenate(feats,axis=1)
    return line,widths,observed,y,d,coverage


def digest_bytes(payload):
    return sha256(payload).hexdigest()


def stamp(path):
    return digest_bytes(path.read_bytes())


def train(r, project, data):
    calls,widths,features,labels,dates,coverage=rooted_fit(r,project,data)
    sets=[np.flatnonzero((dates==d)&(labels==l)) for d in range(2) for l in (False,True)]
    if not all(len(s) for s in sets):
        raise ValueError("Each early date must expose vessels and explicit nonships")
    x={name: torch.from_numpy(matrix(calls,widths,features[int(name=="robust_shift")],r.CUT))
       for name in FIT}
    y=torch.from_numpy(labels.astype(np.float32))
    updates = ceil(EXPOSURE*len(y)/BATCH)
    models={name:[] for name in FIT}
    logs={}
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        batch=np.concatenate([rng.choice(s,size=(updates,BATCH//4),replace=True) for s in sets],axis=1)
        count = np.bincount(batch.ravel(),minlength=len(y))
        log=logs[seed]=dict(sample_order_sha256=digest_bytes(batch.astype("<i8").tobytes()),
                            distinct_objects_exposed=int((count>0).sum()),losses={})
        for name in FIT:
            torch.manual_seed(seed)
            net=nn.Sequential(nn.Linear(x[name].shape[1],12),nn.Tanh(),nn.Linear(12,1))
            sig=digest_bytes(b"".join(v.detach().numpy().astype("<f4").tobytes() for v in net.parameters()))
            assert log.setdefault("initial_parameters_sha256",sig)==sig
            opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
            decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=updates-1,eta_min=.00003)
            for i,idx in enumerate(batch):
                opt.zero_grad(set_to_none=True)
                raw=F.binary_cross_entropy_with_logits(net(x[name][idx]).ravel(),y[idx],reduction="none")
                per_date=raw.reshape((2,BATCH//2)).mean(1)
                loss=per_date.mean() if name=="pooled_true" else TEMPERATURE*(
                     torch.logsumexp(per_date/TEMPERATURE,dim=0)-np.log(2.))
                loss.backward()
                opt.step()
                if i+1<updates:
                    decay.step()
            if not torch.isfinite(loss):
                raise ValueError(name)
            models[name].append(net.eval())
            log["losses"][name]=dict(actual_updates=updates,last_loss=float(loss.detach()))
            print("trained",seed,name,updates,flush=True)
    return models,dict(updates_per_seed=updates,rounds=updates*BATCH/len(y),distinct_fit=len(y),
                distinct_vessels=int(labels.sum()),batch=BATCH,slots=updates*BATCH,counts=[len(s) for s in sets],
                model_parameters=sum(p.numel() for p in net.parameters()),date_role_support=coverage,seeds=logs)


def read(path):
    return json.loads(path.read_bytes())


@torch.inference_mode()
def infer(r,stack,cut,states,widths,features):
    present=widths>0
    scores={}
    for name in FIT:
        values=torch.from_numpy(matrix(stack[present],widths[present],features[int(name=="robust_shift"),present],r.CUT))
        result=np.zeros(len(stack))
        if present.any():
            result[present]=np.mean([torch.sigmoid(-net(values).ravel()).numpy() for net in states[name]],axis=0)
        scores[name]=result
    scores["robust_true_64"]=np.where(widths==64,scores["robust_true"],0.)
    return {name: np.where(stack[:,0]>=cut,s,0.) for name,s in scores.items()}


def matching(marks,cut):
    return {d:{x[2] for x in values if x[1]=="tp" and x[0]>=cut} for d,values in marks.items()}


def evaluate(r,cfar,frames,cut,n,area,variant,strength,original,is_late):
    marks={}
    for day,(graph,calls,penalty) in frames.items():
        values=calls.copy()
        if strength>0:
            values[:,0]-=strength*penalty[variant]
        marks[day]=graph.mark(values)
    ranked=r.engine.rank_inputs(marks)
    api=r.engine.earlier_score
    ids=matching(marks,cut)
    info=dict(strength=strength,frozen=api.snapshot(ranked,cut,n,area),
              lost={d:len(original[d]-s) for d,s in ids.items()},
              gained={d:len(s-original[d]) for d,s in ids.items()})
    edges=api.summarize(ranked,n,area)
    info["strict_cut_at_current_cohort"]=edges["area_precision90"]
    info["strict_point_at_current_cohort"]=api.snapshot(ranked,edges["area_precision90"],n,area)
    if is_late:
        _,threshold=cfar.prefix_metrics(ranked,ceil(.8*n))
        info["same132"]=api.snapshot(ranked,threshold,n,area)
    return info,marks,ranked


def observation(folder, project, data, state, phase, r, cfar, frames, cuts,n,area):
    early = phase=="calibration"
    cut=cuts["stacked"]
    if early:
        state["trained"],state["fit"]=train(r,project,data)
    models=state["trained"]
    inputs,support={},{}
    for day,(graph,base,masks) in frames.items():
        calls=base["stacked"][~masks["either"]]
        at=calls[:,0]>=cut
        high=calls[at]
        widths,readable=readout(r,project,data,day,high)
        values=infer(r,high,cut,models,widths,readable)
        scores={name:np.zeros(len(calls)) for name in ALL}
        for name in ALL:
            scores[name][at]=values[name]
        inputs[day]=(graph,calls,scores)
        marks={m[3]:m[1] for m in graph.mark(high)}
        role=np.array([marks[graph.order[tuple(c[1:])]] for c in high])
        support[day]=dict(high=len(high), per_pulses={w:dict(Counter(role[widths==w])) for w in (64,32,16,0)})
        print(phase,day,support[day],flush=True)
    marks={d:g.mark(c) for d,(g,c,_) in inputs.items()}
    old_ids=matching(marks,cut)
    baseline,_,_=evaluate(r,cfar,inputs,cut,n,area,FIT[0],0.,old_ids,not early)
    old=read(UPSTREAM/NAMES[not early])
    assert old["bases" if early else "views"]["stacked"]["variants"]["either"]["point"] == baseline["frozen"]
    info=dict(baseline=baseline,support=support,protocol=stamp(HERE/"PROTOCOL_ZH.md"),
              upstream=stamp(UPSTREAM/NAMES[not early]),formal_confirmation_scored=False)
    if early:
        trials={name:[evaluate(r,cfar,inputs,cut,n,area,name,w,old_ids,False)[0] for w in WIDTH] for name in ALL}
        selected={k:min((v for v in specs if not any(v["lost"].values())),
                        key=lambda v:(v["frozen"]["fp"],v["strength"])) for k,specs in trials.items()}
        state["choices"]=selected
        info.update(trained=state["fit"],trials=trials,chosen=selected,late_read_before_lock=False)
    else:
        chosen=state["choices"]
        all_results={}
        for name in ALL:
            fixed=chosen[name]
            locked,_,ranked=evaluate(r,cfar,inputs,cut,n,area,name,fixed["strength"],old_ids,True)
            strict=r.engine.earlier_score.snapshot(ranked,fixed["strict_cut_at_current_cohort"],n,area)
            fixed_width=evaluate(r,cfar,inputs,cut,n,area,name,.25,old_ids,True)[0]
            all_results[name]=dict(chosen=locked,inherited_strict_frozen=strict,diagnostic_fixed_p25=fixed_width)
        info.update(arms=all_results,early_sha256=stamp(folder/NAMES[0]))
        selected={k:v["chosen"] for k,v in all_results.items()}
    print(phase,{k:(v["strength"],v["frozen"]["tp"],v["frozen"]["fp"]) for k,v in selected.items()},flush=True)
    r.engine.save(folder/NAMES[not early],info)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    if any((HERE/n).exists()!=a.verify for n in NAMES):
        raise FileExistsError("Expected a new output or an explicit verify")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with TemporaryDirectory(prefix="west_date_phase_",dir=a.data) as tmp:
        work=Path(tmp)
        baseline=work/"inherited"
        baseline.mkdir()
        runner=runpy.run_path(str(UPSTREAM/"study.py"))["run"]
        state={}
        runner(a.project,a.data,baseline,observer=lambda *v:observation(work,a.project,a.data,state,*v))
        for n in NAMES:
            assert (baseline/n).read_bytes()==(UPSTREAM/n).read_bytes()
            if a.verify:
                assert (work/n).read_bytes()==(HERE/n).read_bytes(),n
            else:
                (work/n).replace(HERE/n)
    if a.verify:
        (HERE/"verification.json").write_text(json.dumps(dict(
            byte_exact_digests={n:stamp(HERE/n) for n in NAMES},
            formal_confirmation_scored=False),indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()

