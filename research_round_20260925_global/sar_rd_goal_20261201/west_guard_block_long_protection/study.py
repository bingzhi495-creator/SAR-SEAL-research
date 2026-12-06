"""Test a same-location long-aperture ship protection on the calibrated quarter-block gate."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
QUARTER = ROOT/"west_quarter_guard_exchange"
LONG = ROOT/"west_long_aperture_physical_guard"
ARMS = ("long","short","inverse_long")
LIMITS = (3.,6.,9.,12.,15.,18.)
FILES = ("lock.json","results.json")


def load(path):
    return SimpleNamespace(**runpy.run_path(str(path)))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def restore(drop,signal,control,level):
    if level is None:
        return np.zeros_like(drop)
    return drop & np.isfinite(control) & (signal>level)


def run(project,data,output):
    quarter=load(QUARTER/"study.py")
    longer=load(LONG/"study.py")
    base=load(ROOT/"west_stationary_center_coherence"/"study.py")
    parent=base.load("west_short_vh_parent_support/study.py")
    radar=base.load("west_native_pulse_influence/study.py")
    reader=radar.reader()
    published=read(QUARTER/"lock.json")["selection"]
    assert published["guard_block"]==6.

    def score_with_protection(core, rank, state, baseline, cutoff, n, area):
        phase="calibration" if n!=165 else "historical"
        early=phase=="calibration"
        filename=FILES[not early]
        accurate=read(QUARTER/filename)["frozen_outcomes"]["guard_block"]
        fixed=quarter.score(core,rank,state,baseline,cutoff,n,area,"guard_block",6.)
        assert accurate==fixed
        prior=quarter.score(core,rank,state,baseline,cutoff,n,area)
        measured={}
        evidence={}
        for d,(g,calls,values) in state.items():
            risky=values[:,0]>6.
            ids=np.flatnonzero(risky)
            readings,_=longer.measured(reader,parent.parent_sample,rank,project,data,d,calls[ids])
            bits=longer.choose_supported(readings,1)[:,2]
            wide=readings[:,0,2]
            common=np.isfinite(wide)&np.isfinite(bits)
            roles=core.role_array(g,calls)
            evidence[d]={"risky":dict(Counter(roles[risky].tolist())),
                         "long_common":dict(Counter(roles[ids[common]].tolist()))}
            measured[d]=(g,calls,risky,ids,wide,bits,common)

        def evaluate(arm,limit,quotas=None):
            judgement={}
            details={}
            for d,(g,calls,risky,ids,wide,bits,seen) in measured.items():
                signal=wide if arm=="long" else bits if arm=="short" else -wide
                other=bits if arm!="short" else wide
                if quotas is None:
                    protection=restore(np.ones(len(ids),bool),signal,other,limit)
                else:
                    have=np.flatnonzero(seen)
                    pick=have[np.argsort(-signal[have],kind="stable")[:quotas[d]]]
                    protection=np.zeros(len(ids),bool);protection[pick]=True
                take=risky.copy();take[ids[protection]]=False
                judged=g.mark(calls[~take])
                before,after=core.identities(baseline[d]),core.identities(judged)
                role=core.role_array(g,calls)
                judgement[d]=judged
                details[d]=dict(recovered=int(protection.sum()),roles=dict(Counter(role[ids[protection]].tolist())),
                                gains=len(after-before),losses=len(before-after))
            point=rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(judgement),cutoff,n,area)
            return {"point":point,"identity":details}

        options={arm:{str(t):evaluate(arm,t) for t in LIMITS} for arm in ARMS[:2]}
        if early:
            chosen={}
            for arm,trials in options.items():
                possible=[]
                for value,result in trials.items():
                    q=result["point"]
                    changed=sum(v["recovered"] for v in result["identity"].values())
                    if (changed and not any(x["losses"] for x in result["identity"].values())
                            and q["fp"]<prior["point"]["fp"] and q["breakdown"].get("explicit_nonship",0)<
                            prior["point"]["breakdown"]["explicit_nonship"]):
                        possible.append((q["breakdown"].get("explicit_nonship",0),q["fp"],changed,
                                         -float(value),value))
                chosen[arm]=min(possible)[-1] if possible else None
            order=dict(late_read_before_lock=False)
        else:
            lock=output/FILES[0]
            chosen=read(lock)["selected"]
            control={}
            for t in LIMITS:
                opportunities={d:v["recovered"] for d,v in options["long"][str(t)]["identity"].items()}
                control[str(t)]={arm:evaluate(arm,t,opportunities) for arm in ARMS}
            order=dict(lock_sha256=digest(lock),retrospective_restore_count=control)
        outcomes={a:trials[key] if (key:=chosen[a]) is not None else evaluate(a,None)
                  for a,trials in options.items()}
        receipt=dict(original=prior,existing_quarter=fixed,computed=options,selected=chosen,
                     final=outcomes,support=evidence,formal_confirmation_scored=False,
                     protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),
                     upstream_quarter_sha256=digest(QUARTER/filename),**order)
        rank.engine.save(output/filename,receipt)
        print(phase,chosen,{k:(v["point"]["tp"],v["point"]["fp"]) for k,v in outcomes.items()},flush=True)

    def intercept(core,rank,state,baseline,cutoff,n,area,arm=None,threshold=None,equal=False):
        if arm is None:
            score_with_protection(core,rank,state,baseline,cutoff,n,area)
        return quarter.score(core,rank,state,baseline,cutoff,n,area,arm,threshold,equal)

    with TemporaryDirectory(prefix="quarter_guard_protect_replay_",dir=data) as tmp:
        dest=Path(tmp)
        with patch.dict(quarter.run.__globals__,{"score":intercept,"HERE":QUARTER}):
            quarter.run(project,data,dest)
        for name in FILES:
            assert (dest/name).read_bytes()==(QUARTER/name).read_bytes()

 
def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    a=parser.parse_args()
    if any((HERE/n).exists()!=a.verify for n in FILES):
        parser.error("Check first run or independent verification receipts")
    with TemporaryDirectory(prefix="long_guard_protect_",dir=a.data) as tmp:
        dest=Path(tmp)
        run(a.project,a.data,dest)
        for name in FILES:
            actual=dest/name
            frozen=HERE/name
            if a.verify:
                if actual.read_bytes()!=frozen.read_bytes():
                    raise ValueError(f"Protected quarter gate files differ: {name}")
            else:
                actual.replace(frozen)
    if a.verify:
        report=dict(byte_exact={name:digest(HERE/name) for name in FILES},formal_confirmation_scored=False)
        (HERE/"verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
