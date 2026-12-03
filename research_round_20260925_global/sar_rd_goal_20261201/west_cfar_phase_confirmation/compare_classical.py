"""Compare the already frozen phase confirmation against, and on top of, a classical ensemble."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from math import ceil
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np


from fusion_rules import FEATURES, fit_scales, raw_values

HERE=Path(__file__).resolve().parent
PUB=HERE.parent
main=SimpleNamespace(**runpy.run_path(str(HERE/"replay.py")))
PRIOR=PUB/"west_classical_score_fusion"
METHODS=("original","os","joshi_k","joshi_k_phase256","classical_fusion",
         "classical_phase256","classical_reverse256","classical_incoherent256","classical_excess256")
WIDTHS=(0.,.25,.5,1.)
PHASE_NAMES={k:k.removeprefix("classical_") for k in METHODS if k.startswith("classical_") and k!="classical_fusion"}


def rank(r,frames,name,width=0.,scales=None):
    built={}
    for day,(graph,high,classic,phase,mixture) in frames.items():
        common=np.isfinite(np.column_stack((classic,phase,mixture))).all(1)
        moves=high[common].copy()
        if name=="os":
            moves[:,0]=classic[common,1]
        elif name=="joshi_k":
            moves[:,0]=classic[common,3]
        elif name=="joshi_k_phase256":
            moves[:,0]=main.score_column(classic,phase,"joshi_k","phase256",width,scales["phase"])[common]
        elif name.startswith("classical"):
            mid,iqr=scales["blend"]
            s=(mixture[common]-mid)/iqr
            if name in PHASE_NAMES and width:
                feature=PHASE_NAMES[name]
                _,contrast=raw_values(classic[common],phase[common])
                x=contrast[:,FEATURES.index(feature)]
                p,d=scales["phase"][feature]
                s+=width*np.tanh((x-p)/d)
            moves[:,0]=s
        elif name!="original":
            raise ValueError(name)
        built[day]=graph.mark(moves)
    return r.engine.rank_inputs(built)


def frames_for(r,stage,data,project,early,mixer,prior_scale,scope):
    frames={}
    for day,blocks in stage.items():
        graph,high,values=main.cfar.attach(r,data,project,day,scope,blocks[scope],early)
        cl,ph=values[:,:5],values[:,5:]
        # Preserve the ordinary same-scope trained mapping, including its IQR tails.
        values,_=mixer["combine"](cl,high[:,0],day,prior_scale)
        score=values[:,mixer["ARMS"].index("classical_fusion")]
        frames[day]=graph,high,cl,ph,score
    return frames


def run(data,project,output):
    sys.path[:0]=[str(project/n) for n in ("tools_local","power_rd_projection","")]
    r=SimpleNamespace(**runpy.run_path(str(PUB/"rd_native_spectral_filter/rd_filter.py")))
    mixer=runpy.run_path(str(PRIOR/"classical_mix.py"))
    mix_lock=r.engine.audit.read(PRIOR/"lock.json")
    old=r.engine.audit.read(HERE/"lock.json")
    assert mix_lock["training"]["labels_used"] is False
    assert mix_lock["late_reference_read_before_lock"] is False
    phase=main.phase_reader()
    early={day:main.instrument(data,day,("full",),r,phase)[0] for day in r.wind["EARLY"]}
    group=frames_for(r,early,data,project,True,mixer,mix_lock["coordinates"],"full")
    every=np.vstack([np.column_stack((cl,ph,m)) for _,_,cl,ph,m in group.values()])
    both=np.isfinite(every).all(1)
    assert fit_scales(every[:,:5],every[:,5:9])==old["scales"]
    p,q,z=np.quantile(every[both,-1],[.25,.5,.75])
    scales={"blend":[float(q),float(max(z-p,.125))],"phase":old["scales"]}
    n,a=r.engine.EXPECTED_TRAIN_AND_LOCK
    api=r.engine.earlier_score
    raw=rank(r,group,"original")
    group_n=api.snapshot(raw,r.CUT,n,a)["tp"]
    target=ceil(.8*group_n)
    assert group_n==old["early_common_ship_pool"]
    settings={}
    for arm in METHODS:
        if arm=="joshi_k_phase256":
            src=old["methods"][arm]["selected"]
            settings[arm]={"selected":src,"early_choice_is_published_phase_lock":True}
            continue
        trials=[]
        for w in WIDTHS if arm in PHASE_NAMES else (0.,):
            response=main.met(r,rank(r,group,arm,w,scales),target,n,a)
            if response is not None:
                trials.append(dict(strength=w,threshold=response["threshold"],point=response))
        settings[arm]=dict(selected=min(trials,key=lambda x:(x["point"]["fp"],x["point"]["tp"],x["strength"])),
                           trials=trials)
    lock=output/"classical_lock.json"
    r.engine.save(lock,dict(classical_lock_sha256=main.digest(PRIOR/"lock.json"),
                   phase_lock_sha256=main.digest(HERE/"lock.json"),
                   new_protocol_sha256=main.digest(HERE/"CLASSICAL_CONTROL_ZH.md"),
                   common_july_eligible_ships=group_n,july_target=target,scales=scales,settings=settings,
                   late_reference_read_before_lock=False,formal_confirmation_scored=False))
    print("Frozen classical comparison on July",group_n,flush=True)
    late={day:main.instrument(data,day,tuple(r.engine.SCOPES),r,phase)[0] for day in r.wind["LATE"]}
    seen={}
    for scope,(area,ships) in r.engine.SCOPES.items():
        frames=frames_for(r,late,data,project,False,mixer,mix_lock["coordinates"],scope)
        source=rank(r,frames,"original")
        threshold=min(x[0] for rows in source.values() for x in rows)
        known=api.snapshot(source,threshold,ships,area)["tp"]
        compare={}
        for arm,setting in settings.items():
            chosen=setting["selected"]
            rows=rank(r,frames,arm,chosen["strength"],scales)
            ap=main.cfar.prefix_metrics(rows,1)[0]
            grid={str(f):main.met(r,rows,ceil(f*known),ships,area) for f in (.6,.7,.8,.9)}
            compare[arm]=dict(ap=ap, strength=chosen["strength"], matched_counts=grid,
                              locked=api.snapshot(rows,chosen["threshold"],ships,area))
        coverage={d:int(np.isfinite(np.column_stack((cl,ph,m))).all(1).sum())
                  for d,(_,_,cl,ph,m) in frames.items()}
        seen[scope]=dict(common_observable_ships=known,measured_support=coverage, comparisons=compare)
    r.engine.save(output/"classical_results.json",dict(lock_sha256=main.digest(lock),scopes=seen,
                   status="retrospective_development_scope",formal_confirmation_scored=False))
    print("Scored", {scope:x["common_observable_ships"] for scope,x in seen.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    if a.verify:
        with TemporaryDirectory(prefix="same_cfar_classical_verify_") as t:
            t=Path(t)
            run(a.data,a.project,t)
            docs=("classical_lock.json","classical_results.json")
            assert all((t/name).read_bytes()==(HERE/name).read_bytes() for name in docs)
            (HERE/"classical_verification.json").write_text(json.dumps({
                "exact":{name:main.digest(HERE/name) for name in docs},
                "replayed_latest_common_support":True,"formal_confirmation_scored":False},indent=2)+"\n",encoding="utf8")
    else:
        assert not (HERE/"classical_lock.json").exists()
        run(a.data,a.project,HERE)

