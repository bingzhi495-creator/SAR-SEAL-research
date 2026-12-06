"""Measure local contrast against a candidate's same-Doppler range strip."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
ARMS=("same_doppler","offset_doppler","pooled_frequency")
FILES=("lock.json","results.json")
EPS=1e-25


def load(path):
    return SimpleNamespace(**runpy.run_path(str(PUBLIC/path)))


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def half_contrast(cfar,traces):
    _,scale=cfar.reference_mask(traces)
    standardized=traces/np.maximum(scale,np.maximum(scale.mean(axis=1,keepdims=True)*1e-12,cfar.POWER_EPS))[:,None,:]
    b,n,k=standardized.shape
    full=np.abs(np.fft.fft(standardized*np.hanning(n)[None,:,None],axis=1))**2
    outside=full[:,:,cfar.REF]
    rank=int(np.ceil(.75*outside.shape[2]))-1
    ordered=np.partition(outside,rank,axis=2)[:,:,rank]
    # Use the inherited OS peak in the declared CUT for all denominators.
    w=cfar.ratio(full[:,:,cfar.CUT],ordered[:,:,None])
    freq, col=np.unravel_index(np.argmax(w.reshape(b,-1),axis=1),w.shape[1:])
    col=np.flatnonzero(cfar.CUT)[col]
    halves=standardized.reshape(b,2,n//2,k)
    power=np.abs(np.fft.fft(halves*np.hanning(n//2)[None,None,:,None],n=n,axis=2))**2
    idx=np.arange(b)
    freq_grid=(freq[:,None]+np.arange(-1,2))%n
    ranges=col[:,None]+np.arange(-1,2)
    lookup=power.transpose(0,2,1,3)
    center=lookup[idx[:,None,None],freq_grid[:,:,None],:,ranges[:,None,:]].mean(axis=(1,2))
    refs=lookup[:,:,:,cfar.REF]
    same=np.median(refs[idx[:,None],freq_grid].mean(1),axis=2)
    left=np.median(refs[idx[:,None],(freq_grid-8)%n].mean(1),axis=2)
    right=np.median(refs[idx[:,None],(freq_grid+8)%n].mean(1),axis=2)
    offset=.5*(left+right)
    pooled=np.median(refs,axis=(1,3))
    def db(numerator,denominator):
        return 10*np.log10(np.maximum(numerator,EPS)/np.maximum(denominator,EPS))
    return np.column_stack((db(center,same).min(1),db(center,offset).min(1),
                            db(center,pooled).min(1),db(same,offset).min(1)))


def measure(r,cfar,day,calls):
    values=np.full((len(calls),len(ARMS)+1),np.nan)
    classic=np.full((len(calls),len(cfar.ARMS)),np.nan)
    if day==r.wind["EARLY"][0]:
        return values,classic
    native=r.native
    files,_=native.radar.raw_paths(day)
    points=calls[:,1:].astype(int)
    assert len(np.unique(points,axis=0))==len(points)
    crops,sensors=native.choose_crops(day,points,files)
    bins=defaultdict(list)
    for i,(key,pt,_) in crops.items():
        bins[key].append((i,pt))
    original=cfar.estimate
    for key,rows in bins.items():
        _,_,vv,vh,_=files[key]
        channels=[np.load(path,mmap_mode="r",allow_pickle=False) for path in (vv,vh)]
        for start in range(0,len(rows),16):
            ids,loc=map(np.asarray,zip(*rows[start:start+16]))
            methods=[]
            for arr,parameters in zip(channels,sensors[key],strict=True):
                readout=[]
                def estimate(trace):
                    scores,counts=original(trace)
                    readout.append(half_contrast(cfar,trace)[np.isfinite(scores).all(1)])
                    return scores,counts
                with patch.dict(cfar.take.__globals__,{"estimate":estimate}):
                    old,keep=cfar.take(arr,parameters,loc,native)
                ready=np.isfinite(old).all(1)
                expanded=np.full((len(loc),len(ARMS)+1),np.nan)
                if readout:
                    expanded[ready]=readout[0]
                methods.append((old,keep,expanded))
            vv_data,vh_data=methods
            ready=(vv_data[1]>=12)&(vh_data[1]>=12)&np.isfinite(vv_data[2]).all(1)&np.isfinite(vh_data[2]).all(1)
            values[ids[ready]]=.5*(vv_data[2][ready]+vh_data[2][ready])
            classic[ids[ready],:4]=.5*(vv_data[0][ready]+vh_data[0][ready])
            classic[ids[ready],4]=vh_data[0][ready,3]
    return values,classic


def included(bulk,index,cut):
    good=np.isfinite(bulk).all(1)
    if cut is None:
        return np.ones(len(bulk),bool)
    return (~good)|(bulk[:,index]>=cut)


def marks(frames,index=None,cut=None):
    out={}
    for day,(graph,calls,features,classic) in frames.items():
        take=included(features,index,cut)
        out[day]=graph.mark(calls[take])
    return out


def seen(rows):
    return {row[2] for row in rows if row[1]=="tp"}


def compare(r,frames,marks_before,index,cut,n,area):
    result=marks(frames,index,cut)
    value=r.engine.earlier_score.snapshot(r.engine.rank_inputs(result),r.CUT,n,area)
    changed={day:dict(gained=len(seen(rows)-seen(marks_before[day])),
                      lost=len(seen(marks_before[day])-seen(rows))) for day,rows in result.items()}
    return value,changed


def lock_points(r,frames,n,area):
    before=marks(frames)
    original=r.engine.earlier_score.snapshot(r.engine.rank_inputs(before),r.CUT,n,area)
    assert (original["tp"],original["fp"])==(71,316)
    results={}
    for i,arm in enumerate(ARMS):
        vec=np.concatenate([v[2][np.isfinite(v[2]).all(1),i] for v in frames.values()])
        trial=[]
        for cut in [None,*np.unique(np.quantile(vec,np.linspace(0,1,21))).tolist()]:
            report,shift=compare(r,frames,before,i,cut,n,area)
            trial.append(dict(gate=cut,point=report,ships=shift))
        count_fit=lambda x:all(x["point"]["days"][d].get("tp",0)>=spec["tp"] for d,spec in original["days"].items())
        identity_fit=lambda x:all(q["lost"]==0 for q in x["ships"].values())
        key=lambda x:(x["point"]["fp"],x["gate"] is not None,x["gate"] or 0)
        results[arm]=dict(trials=trial,identities=min(filter(identity_fit,trial),key=key),
                          counts_only=min(filter(count_fit,trial),key=key))
    return results,original


def observations(r,cfar,data,project,days):
    out,receipt={},{}

    for day in days:
        initial=r.engine.original(data,day,"full")
        high=initial[initial[:,0]>=r.CUT]
        values,classic=measure(r,cfar,day,high)
        repeated,meta=cfar.measure(r,data,day,{"full":high})
        np.testing.assert_array_equal(classic,repeated["full"])
        graph,_,_=cfar.attach(r,data,project,day,"full",(initial,high,classic),day in r.wind["EARLY"])
        out[day]=(graph,high,values,classic)
        receipt[day]=meta
        print(day,meta["unique_high_candidates"],meta["common_support"],flush=True)
    return out,receipt


def role_diagnostic(frames):
    result={}
    for day,(graph,calls,features,_) in frames.items():
        role_info=sorted(graph.mark(calls),key=lambda marked:marked[3])
        result[day]=dict(by_role={})
        assert len(role_info)==len(calls)
        labels=np.asarray([m[1] for m in role_info])
        if np.any(np.array([m[0] for m in role_info])!=calls[:,0]):
            raise ValueError("Fixed candidate ordering was not preserved")
        for role in np.unique(labels):
            group=labels==role
            finite=group & np.isfinite(features).all(1)
            result[day]["by_role"][role]=dict(total=int(group.sum()),measured=int(finite.sum()),
                 q10_q50_q90=np.quantile(features[finite],[.1,.5,.9],axis=0).tolist() if finite.any() else None)
    return result


def run(project,data,out):
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project)
    sys.path[:0]=[str(project/n) for n in ("tools_local","power_rd_projection","local_rd_input","")]
    cfar=load("west_joshi_rd_cfar_baseline/cfar.py")
    r=load("rd_native_spectral_filter/rd_filter.py")
    n,area=r.engine.EXPECTED_TRAIN_AND_LOCK
    early,early_receipt=observations(r,cfar,data,project,r.wind["EARLY"])
    prior=read(PUBLIC/"west_joshi_rd_cfar_baseline/lock.json")
    locked,original=lock_points(r,early,n,area)
    classic_early={k:(v[0],v[1],v[3]) for k,v in early.items()}
    # Check old academic filter directly, keeping array and input evidence constant.
    legacy=cfar.operating(r,classic_early)
    for k in ("ordinary_threshold","per_day_must_keep","full_scope_filters"):
        assert legacy[k]==prior[k]
    file=out/"lock.json"
    r.engine.save(file,dict(choices=locked,original=original,support=early_receipt,
                           protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),late_read_before_lock=False))
    print("July locked",digest(file),flush=True)
    area,n=r.engine.SCOPES["full"]
    late,support=observations(r,cfar,data,project,r.wind["LATE"])
    before=marks(late)
    orig=r.engine.earlier_score.snapshot(r.engine.rank_inputs(before),r.CUT,n,area)
    assert (orig["tp"],orig["fp"])==(136,631)
    classic_late={k:(v[0],v[1],v[3]) for k,v in late.items()}
    gates=prior["full_scope_filters"]
    old=read(PUBLIC/"west_joshi_rd_cfar_baseline/results.json")
    paper={}
    for a in ("joshi_k","joshi_k_vh"):
        gate=gates[a]["selected"]["score_gate"]
        rows=cfar.rank(r,classic_late,a,gate)
        paper[a]=r.engine.earlier_score.snapshot(rows,r.CUT,n,area)
    assert [(q["tp"],q["fp"]) for q in paper.values()]==[(136,610),(136,607)]
    evaluation={}
    for i,(arm,chosen) in enumerate(locked.items()):
        per={k:compare(r,late,before,i,chosen[k]["gate"],n,area) for k in ("identities","counts_only")}
        # Same-support diagnostic ranks only locations for which both half-power readouts are present.
        measured={}
        for day,(graph,calls,features,_) in late.items():
            ready=np.isfinite(features).all(1)
            selected=calls[ready].copy()
            selected[:,0]=features[ready,i]
            measured[day]=graph.mark(selected)
        marks_i=r.engine.rank_inputs(measured)
        fitted,cut=cfar.prefix_metrics(marks_i,99)
        snapshot=r.engine.earlier_score.snapshot(marks_i,cut,n,area)
        evaluation[arm]=dict(frozen=per,common_support_ap=fitted,same_99_on_common_support=snapshot)
    r.engine.save(out/"results.json",dict(original=orig,prior_joshi=paper,replay=evaluation,
                    role_reads=role_diagnostic(late),support=support,lock_sha256=digest(file),
                    formal_confirmation_scored=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    assert all((HERE/name).exists()==a.verify for name in FILES)
    with TemporaryDirectory(prefix="west_half_local_ridge_",dir=a.data) as tmp:
        out=Path(tmp)
        run(a.project,a.data,out)
        if a.verify:
            for name in FILES:
                assert (HERE/name).read_bytes()==(out/name).read_bytes()
            (HERE/"verification.json").write_text(json.dumps({name:digest(HERE/name) for name in FILES},indent=2)+"\n",encoding="utf8")
        else:
            for name in FILES:(out/name).replace(HERE/name)


if __name__=="__main__":
    main()
