"""Read measured long VH apertures at the fixed historical RD alerts."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.stats import rankdata


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
READOUT = ROOT/"native_rd_equal_object_bandwidth"/"study.py"
BASE_APERTURE = ROOT/"native_rd_equal_object_aperture"/"study.py"
AFFINITY = ROOT/"west_split_spectrum_affinity"
LENGTHS = (128,64,32,16,8)
COLUMNS = np.arange(-16,17)
ARMS = ("native_pool","fixed_3","fixed_12","fixed_48")
MODES = ("only128","adaptive128","adaptive64")
LIMITS = (-9.,-6.,-3.,0.,1.5,3.,4.5,6.,9.,12.)
QUOTAS = (.01,.03,.05,.10)
FILES = ("lock.json","results.json")


def loaded(path):
    return SimpleNamespace(**runpy.run_path(str(path)))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def features(wave, bw=None, base=None):
    bw = bw or loaded(READOUT)
    base = base or runpy.run_path(str(BASE_APERTURE))
    if wave.ndim!=3 or wave.shape[1] not in LENGTHS or wave.shape[2]!=33 or not np.isfinite(wave).all():
        raise ValueError("Expected finite physical windows with 33 native range columns")
    # At eight pulses the same transforms still use only the real eight samples.
    x=[bw.views(w,base)[[1,2,3,4]] for w in wave]
    return np.asarray(x,dtype=float).reshape(len(wave),len(ARMS))


def choose_supported(values, start):
    cut=values[:,start:]
    found=np.isfinite(cut).all(axis=2)
    return cut[np.arange(len(cut)),found.argmax(axis=1)]


def measured(reader,parent,radar,project,data,day,calls):
    out=np.full((len(calls),len(LENGTHS),len(ARMS)),np.nan)
    room=np.full((len(calls),len(LENGTHS)),-np.inf)
    preference=np.full_like(room,4.)
    if not len(calls):
        return out,preference
    bw=loaded(READOUT)
    base=runpy.run_path(str(BASE_APERTURE))
    xy,lon,lat,zone=reader["ground_positions"](radar,project,data,day,calls[:,1:].astype(int))
    directory=reader["BASE"].source_dir(project,day)
    measured_count=0
    for samples,geo,ids,rows,center,x in reader["chip_centers"](radar,directory,day,xy,lon,lat,zone):
        x=x[:,None]+COLUMNS
        for j,n in enumerate(LENGTHS):
            if n>len(samples):
                continue
            shifts=(0,-1,1) if n==8 else (0,)
            for order,move in enumerate(shifts):
                t=center[:,None]+move+np.arange(-n//2,n//2)
                margin=np.minimum.reduce((rows,511-rows,t[:,0],len(samples)-1-t[:,-1],
                                          x[:,0],samples.shape[1]-1-x[:,-1]))
                better=(order<preference[ids,j]) | ((order==preference[ids,j]) & (margin>room[ids,j]))
                each=np.flatnonzero((margin>=0)&better)
                for start in range(0,len(each),32):
                    i=each[start:start+32]
                    tt,xx=t[i,:,None],x[i,None,:]
                    admitted=parent(geo,tt,xx).all(axis=(1,2))
                    if n>8:
                        admitted |= geo.valid(tt,xx).all(axis=(1,2))
                    i=i[admitted]
                    if len(i)==0:
                        continue
                    wave=samples[t[i,:,None],x[i,None,:]]
                    wave_half=wave.reshape(len(wave),2,n//2,33)
                    target=wave_half[:,:,1:-1,14:19]
                    guard=wave_half[:,:,1:-1,np.r_[0:11,22:33]]
                    valid=(np.isfinite(wave).all(axis=(1,2))
                           & np.any(target!=0,axis=(2,3)).all(axis=1)
                           & np.any(guard!=0,axis=(2,3)).all(axis=1))
                    k=i[valid]
                    if len(k):
                        out[ids[k],j]=features(wave[valid],bw,base)
                        room[ids[k],j]=margin[k]
                        preference[ids[k],j]=order
                        measured_count+=len(k)
    assert np.array_equal(np.isfinite(out).all(axis=2),np.isfinite(room))
    return out,preference


def support_report(shared,graph,calls,grades,preferences):
    role=shared.role_array(graph,calls)
    finite=np.isfinite(grades).all(axis=2)
    known=np.isin(role,("tp","explicit_nonship"))
    count=lambda mask:dict(Counter(role[mask].tolist()))
    report={}
    taken=np.zeros(len(role),bool)
    for j,n in enumerate(LENGTHS):
        independent=finite[:,j]
        strongest=independent&~taken
        mask=independent&known
        truth=role[mask]=="tp"
        spectrum={}
        for i,arm in enumerate(ARMS):
            ranks=rankdata(grades[mask,j,i])
            good=int(truth.sum())
            bad=len(truth)-good
            spectrum[arm]=float((ranks[truth].sum()-good*(good+1)/2)/(good*bad)) if good and bad else None
        report[n]=dict(every_observed=count(independent), longest_observed=count(strongest), known_auc=spectrum)
        if n==8:
            report[n]["only8_shifts"]={str(move):int((strongest&(preferences[:,j]==order)).sum())
                for order,move in enumerate((0,-1,1))}
        taken |= independent
    report["unmeasured"]=count(~taken)
    report["common_128_with_lower"]=count(finite[:,0]&finite[:,1:].any(axis=1))
    return report


def run(project,data,output):
    shared=loaded(ROOT/"west_stationary_center_coherence"/"study.py")
    source=shared.load("west_native_pulse_influence/study.py")
    affine=shared.load("west_split_spectrum_affinity/study.py")
    holder=shared.load("west_held_multitaper_line/study.py")
    parent=shared.load("west_short_vh_parent_support/study.py")
    reader=source.reader()
    stack=shared.load("west_existing_gate_stack/study.py")

    def observer(phase,rank,cfar,frames,cuts,n,area):
        early=phase=="calibration"
        filename=FILES[not early]
        cut=cuts["stacked"]
        anchor=read(AFFINITY/filename)
        lists,old,inherited=shared.current_candidates(rank,frames,cut,project,data,anchor,holder,affine,source)
        originals={d:g.mark(raw) for d,(g,raw,_) in lists.items()}
        marks0={d:g.mark(calls) for d,(g,_,calls) in lists.items()}
        ids={d:shared.identities(marks) for d,marks in originals.items()}
        assert holder.snapshot(rank.engine,originals,cut,n,area,ids)["point"]==old
        assert holder.snapshot(rank.engine,marks0,cut,n,area,ids)==inherited
        scope={}
        support={}
        for day,(graph,_,calls) in lists.items():
            grade,priority=measured(reader,parent.parent_sample,rank,project,data,day,calls)
            support[day]=support_report(shared,graph,calls,grade,priority)
            modes={"only128":grade[:,0],"adaptive128":choose_supported(grade,0),
                   "adaptive64":choose_supported(grade,1)}
            scope[day]=(graph,calls,modes)
            print(phase,day,{m:sum(v["longest_observed"].values()) for m,v in support[day].items()
                             if isinstance(m,int)},flush=True)

        def score(m):
            return source.score(rank,cfar,m,marks0,cut,n,area)

        base=score(marks0)
        assert base["point"]==inherited["point"]
        options={}
        for mode in MODES:
            for j,arm in enumerate(ARMS):
                choices={}
                for floor in LIMITS:
                    selections={d:g.mark(calls[~(signals[mode][:,j]<floor)]) for d,(g,calls,signals) in scope.items()}
                    choices[str(floor)]=score(selections)
                options[f"{mode}/{arm}"]=choices
        if early:
            selected={}
            for mode,options_here in options.items():
                possible=[(v["point"]["breakdown"].get("explicit_nonship",0),v["point"]["fp"],float(t),t)
                          for t,v in options_here.items() if not any(v["lost"].values())
                          and v["point"]["fp"]<base["point"]["fp"]
                          and v["point"]["breakdown"].get("explicit_nonship",0)<
                          base["point"]["breakdown"]["explicit_nonship"]]
                selected[mode]=min(possible)[-1] if possible else None
            stage=dict(late_read_before_lock=False)
        else:
            lock=output/FILES[0]
            selected=read(lock)["selected"]
            matched={}
            for quota in QUOTAS:
                picked={}
                for mode in ("only128","adaptive64"):
                    for j,arm in enumerate(ARMS):
                        local={}
                        quota_count={}
                        for day,(g,calls,modes) in scope.items():
                            common=np.flatnonzero(np.isfinite(modes["only128"][:,0])&np.isfinite(modes["adaptive64"][:,0]))
                            limit=int(round(len(common)*quota))
                            at=common[np.argsort(modes[mode][common,j],kind="stable")[:limit]]
                            keep=np.ones(len(calls),bool)
                            keep[at]=False
                            local[day]=g.mark(calls[keep])
                            quota_count[day]=limit
                        picked[f"{mode}/{arm}"]=dict(scored=score(local),deletions=quota_count)
                matched[str(quota)]=picked
            stage=dict(lock_sha256=digest(lock), retrospective_equal_rejection_count=matched)
        outcomes={k:options[k][v] if v is not None else base for k,v in selected.items()}
        rank.engine.save(output/filename,dict(frozen=base,fixed_tests=options,selected=selected,
                       frozen_outcomes=outcomes,coverage=support,formal_confirmation_scored=False,
                       protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),previous_sha256=digest(AFFINITY/filename),**stage))
        print(phase,selected,{k:(v["point"]["tp"],v["point"]["fp"]) for k,v in outcomes.items()},flush=True)

    with TemporaryDirectory(prefix="west_long_guard_prior_",dir=data) as t:
        temp=Path(t)
        stack.run(project,data,temp,observer=observer)
        for r in FILES:
            assert (temp/r).read_bytes()==(shared.STACK/r).read_bytes()


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    if any((HERE/f).exists()!=a.verify for f in FILES):
        p.error("Check current first-run or existing replay receipts")
    with TemporaryDirectory(prefix="west_long_guard_eval_",dir=a.data) as t:
        temp=Path(t)
        run(a.project,a.data,temp)
        for name in FILES:
            candidate,original=temp/name,HERE/name
            if a.verify:
                if candidate.read_bytes()!=original.read_bytes():
                    raise ValueError(f"Historical long-window replay disagreed: {name}")
            else:
                candidate.replace(original)
    if a.verify:
        result=dict(byte_exact={name:digest(HERE/name) for name in FILES},formal_confirmation_scored=False)
        (HERE/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
