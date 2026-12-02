"""Compare intact and subset weak tails for bounded suppression on early candidates."""

import argparse
from collections import Counter
import hashlib
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"west_budget_tail_training"))
from train_tail import train_rows, model, bridge

weak_path = HERE.parent/"west_tail_support_audit"/"audit.py"
weak_spec = importlib.util.spec_from_file_location("west_tail_support", weak_path)
weak_module = importlib.util.module_from_spec(weak_spec)
weak_spec.loader.exec_module(weak_module)
training_weak_rows = weak_module.training_weak_rows

ARMS = ("no_weak_tail", "block_110", "wide_110", "all_870")


def calibrate_heads(data, cutoff):
    base, group, _ = train_rows(data)
    known = base[group != 2]
    ids = group[group != 2]
    library = training_weak_rows(data, above_lock_only=True)
    dimensions = {}
    local, broad, complete = [], [], []
    for day, prepared in library.items():
        current = prepared["high"][prepared["high"][:,0]>=cutoff]
        full = prepared["all_far"]
        assert np.all(full[:,0]>=cutoff)
        rng = np.random.default_rng([int(day),711])
        picked = rng.choice(len(full),len(current),replace=False)
        local.append(current)
        broad.append(full[picked])
        complete.append(full)
        dimensions[day] = dict(all_weak_values=len(full), matched_draw=len(current))
    weak_banks = tuple(np.vstack(x) for x in (local,broad,complete))
    assert tuple(len(w) for w in weak_banks)==(110,110,870)
    center,scale=known.mean(0),np.maximum(known.std(0),.1)
    arrays = dict(center=center,scale=scale)
    summary = {}
    for arm,w in zip(ARMS,(weak_banks[0],*weak_banks),strict=True):
        x = torch.from_numpy(model.standardize(np.vstack((known,w)),center,scale))
        roles = torch.from_numpy(np.r_[ids,np.full(len(w),2)])
        original = torch.from_numpy(np.r_[known[:,0],w[:,0]].astype("f4"))
        boat = (roles == 1) & (original >= cutoff)
        nonship = roles == 0
        unknown = roles == 2
        skip = math.ceil(.10*len(w))
        stop = skip + math.ceil(.05*len(w))
        def objective(values, unused_roles, unused_arm, unused_pairs):
            keep=F.softplus((cutoff+.05-values[boat])/.15).mean()
            top=torch.topk(values[nonship],8).values[3:]
            drop=F.softplus((top-cutoff+.10)/.15).mean()
            risk=0.
            if arm != "no_weak_tail":
                questionable=torch.topk(values[unknown],stop).values[skip:]
                risk=.5*F.softplus((questionable-cutoff+.05)/.15).mean()
            return (8*keep+drop+risk)/9
        summary[arm] = dict(roles=Counter(roles.tolist()), active_ships=int(boat.sum()),
                            weak_skipped=skip,weak_tail_used=stop-skip,seeds={})
        for seed in model.SEEDS:
            state, stats = model.fit(x,original,roles,arm,None,seed,primary=objective)
            arrays.update({f"{arm}_{seed}_{k}":v for k,v in state.items()})
            summary[arm]["seeds"][str(seed)]=stats
    np.savez(data/HERE.name/"weights.npz", **arrays)
    model.prior.put("training.json",dict(known_roles=Counter(ids.tolist()),weak_per_date=dimensions,
        architecture=summary,cutoff=cutoff,updates=model.UPDATES,seeds=model.SEEDS,
        weak_identity_supervised=False))


def replay(data,day):
    folder=data/HERE.name
    source=data/model.prior.prior.HERE.name/f"{day}_features.npz"
    diagnostics={}
    with (np.load(source,allow_pickle=False) as v,np.load(folder/"weights.npz",allow_pickle=False) as w):
        for scope in (("full",) if day in model.prior.EARLY else ("full","sub")):
            c=model.original(day,data,scope)
            y=np.column_stack((c[:,0],v[scope+"_features"][:,:24])).astype("f4")
            x=model.standardize(y,w["center"],w["scale"])
            result={"ordinary":c}
            diagnostics[scope]={}
            for arm in ARMS:
                delta=np.mean([model.MAX_PENALTY*expit(model.predict(x,w,arm,seed))
                               for seed in model.SEEDS],axis=0)
                assert np.all((delta>=0.) & (delta<=model.MAX_PENALTY))
                score=c[:,0]-delta
                ix=np.argsort(-score,kind="stable")
                result[arm]=np.column_stack((score[ix],c[ix,1:]))
                np.testing.assert_array_equal(result[arm][np.argsort(ix),1:],c[:,1:])
                diagnostics[scope][arm]=dict(minimum=float(delta.min()),maximum=float(delta.max()))
            suffix="" if scope=="full" else "_sub"
            np.savez_compressed(folder/f"{day}{suffix}_calls.npz",**result)
    previous=model.prior.get(HERE.parent/"candidate_background_control"/f"scan_{day}.json")
    model.prior.put(f"scan_{day}.json",dict(previous,checked_suppression=diagnostics))


def run(stage,data):
    (data/HERE.name).mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model.prior.HERE=model.SCORE.HERE=bridge.HERE=HERE
    p=HERE.parent/"dense_polar_channels"/"thresholds.json"
    cutoff=model.prior.get(p)["locks"]["aligned"]["cal_recall80"]
    if stage=="calibrate":
        calibrate_heads(data,cutoff)
        for day in model.prior.EARLY: replay(data,day)
        model.SCORE.calibrate(data)
        return
    lock=HERE/"thresholds.json"
    digest=hashlib.sha256(lock.read_bytes()).hexdigest()
    assert model.prior.get(lock)["ships"]==88
    for day in model.prior.LATER: replay(data,day)
    model.SCORE.evaluate(data)
    bridge.common_threshold(data,cutoff)
    assert hashlib.sha256(lock.read_bytes()).hexdigest()==digest


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("calibrate","evaluate"))
    cli.add_argument("data",type=Path)
    args=cli.parse_args()
    run(args.stage,args.data)


