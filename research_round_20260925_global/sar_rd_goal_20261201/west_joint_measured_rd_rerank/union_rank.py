"""Reorder only jointly measurable native RD proposals after July calibration."""
import argparse
import json
from math import ceil
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SHORT = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_guard_aperture_adaptation/adaptive.py")))
DIGEST = SHORT.digest
ARMS = ("old", "k", "short", "k_first")
WIDTHS = (0., .25, .5, 1.)


def measure(r,cfar,project,data,day,scopes):
    windows = SHORT.prepare(r,cfar,project,data,day,scopes)
    scores, _ = cfar.measure(r,data,day,{s:a[a[:,0]>=r.CUT] for s,(_,a,_) in windows.items()})
    found={}
    for scope,(graph,original,z) in windows.items():
        high=original[:,0]>=r.CUT
        k=np.full(len(original),np.nan)
        k[high]=np.log1p(np.maximum(0.,scores[scope][:,3]))
        short=z[:,2,0]
        found[scope]=graph,original,np.column_stack((k,short))
    return found


def support(values):
    return np.isfinite(values).any(1)


def scales(frames, cut):
    old = np.concatenate([a[:,0] for _,a,_ in frames.values()])
    high = np.vstack([z[a[:,0]>=cut] for _,a,z in frames.values()])
    def scale(x):
        lo,med,hi=np.quantile(x[np.isfinite(x)],[.25,.5,.75])
        return [float(med),float(max(hi-lo,.125))]
    return [scale(old),scale(high[:,0]),scale(high[:,1])]


def rank(r,frames,arm,weight,norm,full=False):
    seen = {}
    for day,(graph,original,x) in frames.items():
        ok = np.ones(len(original),bool) if full else support(x)
        rows = original[ok].copy()
        rows[:,0]=(rows[:,0]-norm[0][0])/norm[0][1]
        if weight:
            z=x[ok]
            if arm=="k_first":
                use_k=np.isfinite(z[:,0])
                evidence=np.where(use_k,(z[:,0]-norm[1][0])/norm[1][1],(z[:,1]-norm[2][0])/norm[2][1])
            else:
                column=("k","short").index(arm)
                m,s=norm[1+column]
                evidence=(z[:,column]-m)/s
            rows[:,0]+=weight*np.tanh(np.nan_to_num(evidence,nan=0.))
        seen[day]=graph.mark(rows)
    return r.engine.rank_inputs(seen)


def choose(r,cfar,frames):
    n,area=r.engine.EXPECTED_TRAIN_AND_LOCK
    api=r.engine.earlier_score
    norm=scales(frames,r.CUT)
    unchanged_cut=float((r.CUT-norm[0][0])/norm[0][1])
    reference=api.snapshot(rank(r,frames,"old",0.,norm,full=True),unchanged_cut,n,area)
    assert [reference["days"][d]["tp"] for d in SHORT.DATES[:2]]==[22,49]
    methods={}
    for arm in ARMS:
        choices=[]
        for w in ((0.,) if arm=="old" else WIDTHS):
            rows=rank(r,frames,arm,w,norm)
            cuts=[cfar.prefix_metrics({d:rows[d]},target["tp"])[1] for d,target in reference["days"].items()]
            high=None if any(c is None for c in cuts) else api.snapshot(rows,min(cuts),n,area)
            strict=api.snapshot(rows,api.summarize(rows,n,area)["area_precision90"],n,area)
            choices.append(dict(width=w,high=high,strict=strict))
        result={}
        for mode in ("high","strict"):
            candidates=[p for p in choices if p[mode] is not None]
            def key(item):
                obs=item[mode]
                return (obs["fp"],item["width"]) if mode=="high" else (-obs["tp"],obs["fp"],item["width"])
            selected=min(candidates,key=key,default=None)
            result[mode]=None if selected is None else dict(width=selected["width"],point=selected[mode])
        methods[arm]=dict(**result,trials=choices)
    return dict(protocol_sha256=DIGEST(HERE/"PROTOCOL_ZH.md"),norm=norm,methods=methods,original_nominal=reference,
                read_late_reference_before_freeze=False,formal_confirmation_scored=False)


def assess(r,cfar,frames,lock,n,area):
    api=r.engine.earlier_score
    norm=lock["norm"]
    cut=lock["original_nominal"]["threshold"]
    nominal=api.snapshot(rank(r,frames,"old",0.,norm,full=True),cut,n,area)
    pruned=api.snapshot(rank(r,frames,"old",0.,norm),cut,n,area)
    caps={}
    for d,(graph,a,z) in frames.items():
        m=support(z)
        high=a[:,0]>=r.CUT
        caps[d]=dict(proposals=int(m.sum()),old_high=int((m&high).sum()),
                     all_hits=SHORT.capacity(graph,a,m),old_high_hits=SHORT.capacity(graph,a,m&high))
    table={}
    for arm,modes in lock["methods"].items():
        arms={}
        for mode in ("high","strict"):
            frozen=modes[mode]
            if frozen is None:
                arms[mode]=None
                continue
            rows=rank(r,frames,arm,frozen["width"],norm)
            summary=api.summarize(rows,n,area)
            arms[mode]=dict(width=frozen["width"],point=api.snapshot(rows,frozen["point"]["threshold"],n,area),
                            same_80=SHORT.matched(r,cfar,rows,ceil(.8*n),n,area),
                            area_budget=api.snapshot(rows,summary["area"],n,area),
                            strict_budget=api.snapshot(rows,summary["area_precision90"],n,area))
        table[arm]=arms
    return dict(reference_ships=n,area_km2=area,upper_support=caps,original_nominal=nominal,
                original_nominal_minus_no_measure=pruned,methods=table)


def run(project,data,output):
    sys.path[:0]=[str(project/s) for s in ("tools_local","power_rd_projection","local_rd_input","")]
    r=SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    cfar=SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_joshi_rd_cfar_baseline/cfar.py")))
    assert tuple(r.wind["EARLY"])+tuple(r.wind["LATE"])==SHORT.DATES
    early={d:measure(r,cfar,project,data,d,("full",))["full"] for d in SHORT.DATES[:2]}
    frozen=choose(r,cfar,early)
    r.engine.save(output/"lock.json",frozen)
    print("Frozen July eligible union", {a:(v["high"] and v["high"]["width"],v["strict"] and v["strict"]["width"])
                                        for a,v in frozen["methods"].items()},flush=True)
    late={d:measure(r,cfar,project,data,d,tuple(r.engine.SCOPES)) for d in SHORT.DATES[2:]}
    result={s:assess(r,cfar,{d:v[s] for d,v in late.items()},frozen,n,area)
            for s,(area,n) in r.engine.SCOPES.items()}
    original=result["full"]["original_nominal"]
    assert (original["tp"],original["fp"])==(136,631)
    r.engine.save(output/"results.json",dict(scopes=result,lock_sha256=DIGEST(output/"lock.json"),
                                            formal_confirmation_scored=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if args.verify:
        with TemporaryDirectory(prefix="verify_union_rd_") as stage:
            temp=Path(stage)
            run(args.project,args.data,temp)
            names=("lock.json","results.json")
            assert all((temp/n).read_bytes()==(HERE/n).read_bytes() for n in names)
        (HERE/"verification.json").write_text(json.dumps(
            dict(byte_exact={n:DIGEST(HERE/n) for n in names},formal_confirmation_scored=False),
            indent=2)+"\n",encoding="utf-8")
    else:
        assert not (HERE/"lock.json").exists()
        run(args.project,args.data,HERE)

