"""Measure leave-one-pulse-block sensitivity beside a locked civilian ship detector."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
HALF = 32
TIME = np.arange(HALF)
MASKS = np.asarray([[TIME//8 != j for j in range(4)],[TIME%4 != j for j in range(4)]])
ARMS = ("contiguous","interleaved","power_block","original_order")
QUANTILES = (.60,.70,.80,.90,.95,.98)
ALLOWANCES = (0,1,2)


def coherence(rows, keep):
    selected = rows*keep
    weighted_n = keep.sum(axis=-1)
    den = weighted_n*np.square(abs(selected)).sum(axis=-1)
    num = np.square(abs(selected.sum(axis=-1)))
    return np.clip(np.divide(num,den,out=np.zeros_like(num),where=den>0),0.,1.)


def pulse_scores(x):
    matrix = np.asarray(x,dtype=np.complex128)
    if matrix.ndim != 2 or matrix.shape[1] != 2*HALF or not np.isfinite(matrix).all():
        raise ValueError("Expected finite 64-pulse rows")
    halves = matrix.reshape(-1,2,HALF)
    power = np.square(abs(halves))
    mass = power.sum(axis=-1)
    if np.any(mass<=0):
        raise ValueError("Both independently observed halves need nonzero data")
    frequencies = np.argmax(abs(np.fft.fft(halves*np.hanning(HALF),n=128,axis=-1))**2,axis=-1)
    observed = halves*np.exp(-2j*np.pi*frequencies[:,::-1,None]*TIME/128)
    intact = coherence(observed,np.ones(HALF,dtype=bool))
    withheld = coherence(observed[:,:,None,None,:],MASKS)
    effects = np.maximum(intact[:,:,None]-withheld.min(axis=-1),0.).mean(axis=1)
    blocks = power.reshape(-1,2,4,8).sum(axis=-1)
    energy = (blocks.max(axis=-1)/mass-.25).mean(axis=1)
    return np.column_stack((effects,energy))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_bytes((json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n").encode("utf8"))


def statistics(old, graph, calls, readings):
    present = np.isfinite(readings).all(axis=1)
    roles_by_index = {m[3]:m[1] for m in graph.mark(calls)}
    labels = np.array([roles_by_index[graph.order[tuple(c[1:])]] for c in calls])
    known = present & np.isin(labels,("tp","explicit_nonship"))
    values = dict(present=int(present.sum()),candidates=len(calls),
                  measured_by_role=dict(Counter(labels[present].tolist())),
                  missing_by_role=dict(Counter(labels[~present].tolist())),
                  auc_for_ship={arm:old["auc"](-readings[known,i],labels[known]=="tp")
                                for i,arm in enumerate(ARMS)})
    values["median_by_role"] = {
        role:{arm:float(np.median(readings[present & (labels==role),i]))
              for i,arm in enumerate(ARMS)}
        for role in old["ROLES"] if np.any(present & (labels==role))}
    return values


def if_reachable(point, target):
    return point if point is not None and point["tp"] >= target else None


def compare(old, project, data, scratch, phase, core, cfar, frames, cuts, n, area):
    cut = cuts["stacked"]
    groups = {}
    supports = {}
    expected_input = old["measure"].__globals__
    with patch.dict(expected_input,dict(ARMS=ARMS[:-1],influence=pulse_scores)):
        for day,(graph,scores,masks) in frames.items():
            stacked = scores["stacked"]
            top = stacked[(stacked[:,0]>=cut)&(~masks["either"])]
            features = old["measure"](core,project,data,day,top)
            features = np.column_stack((features,-top[:,0]))
            groups[day] = graph,top,features
            supports[day] = statistics(old,graph,top,features)
    initial = {day:g.mark(top) for day,(g,top,_) in groups.items()}
    baseline = old["score"](core,cfar,initial,initial,cut,n,area)
    filename = "lock.json" if phase=="calibration" else "results.json"
    old_result = old["read"](Path(old["HERE"])/filename)
    if baseline["point"]!=old_result["baseline"]["point"]:
        raise ValueError("Inherited lock does not reproduce the baseline")
    for day,old_support in old_result["support"].items():
        if supports[day]["measured_by_role"]!=old_support["measured_by_role"]:
            raise ValueError("Readout support differs from the original short-window baseline")
    early = phase=="calibration"
    train_lock = scratch/"pulse_block_lock.json"
    train = None if early else json.loads(train_lock.read_bytes())
    fixed_values = {}
    decisions, branches = {}, {}
    for i,name in enumerate(ARMS):
        if early:
            values = np.concatenate([v[:,i][np.isfinite(v).all(axis=1)] for _,_,v in groups.values()])
            thresholds = np.quantile(values,QUANTILES,method="higher").tolist()
        else:
            thresholds = train["thresholds"][name]
        fixed_values[name] = thresholds
        attempts = []
        for quantile,threshold in zip(QUANTILES,thresholds):
            kept = {day:g.mark(top[~(np.isfinite(a).all(axis=1)&(a[:,i]>threshold))])
                    for day,(g,top,a) in groups.items()}
            result = old["score"](core,cfar,kept,initial,cut,n,area)
            if n==165:
                result["same132"] = if_reachable(result["same132"],132)
            attempts.append(dict(quantile=quantile,threshold=threshold,**result))
        branches[name] = attempts
        allowed = {}
        for budget in ALLOWANCES:
            if early:
                eligible = []
                for index, row in enumerate(attempts):
                    point = row["point"]
                    lost = sum(row["lost"].values())
                    if lost <= budget and point["fp"]<baseline["point"]["fp"]:
                        rank = (point["fp"],point["breakdown"].get("explicit_nonship",0),lost,-row["threshold"],index)
                        eligible.append(rank)
                allowed[str(budget)] = min(eligible)[-1] if eligible else None
            else:
                index = train["selected"][name][str(budget)]
                allowed[str(budget)] = baseline if index is None else attempts[index]
        decisions[name] = allowed
    out = dict(phase=phase, train_or_historical=[n,area], support=supports, protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),
               baseline=baseline,formal_scored_area_km2=0,diagnostic=branches)
    if early:
        out.update(thresholds=fixed_values,selected=decisions)
    else:
        out.update(lock_sha256=digest(train_lock),frozen=decisions)
    name = "pulse_block_"+filename
    if early:
        save(scratch/"pulse_block_lock.json",out)
    else:
        save(scratch/name,out)
    print(phase,{d:v["present"] for d,v in supports.items()},
          decisions if early else {mode:{k:(v["point"]["tp"],v["point"]["fp"]) for k,v in point.items()}
                                      for mode,point in decisions.items()},flush=True)


def main(project,data,public,destination):
    old = runpy.run_path(str(public/"west_native_pulse_influence"/"study.py"))
    run = runpy.run_path(str(public/"west_existing_gate_stack"/"study.py"))["run"]
    with TemporaryDirectory(prefix="west_rd_pulse_blocks_",dir=data) as temp:
        scratch = Path(temp)
        def observe(phase, *args):
            compare(old,project,data,scratch,phase,*args)

        run(project,data,scratch,observer=observe)
        for name in ("lock.json","results.json"):
            filepath = destination/name
            if filepath.exists():
                raise FileExistsError(filepath)
            filepath.write_bytes((scratch/("pulse_block_"+name)).read_bytes())


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("project","data","public","destination"):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    main(args.project,args.data,args.public,args.destination)
