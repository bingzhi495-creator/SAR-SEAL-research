"""Train fixed-scope candidate heads for marginal, paired, and permuted local tails."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"west_complete_rd_fallback"))
import bridge

model = bridge.model
ARMS = ("scalar","marginal","paired","permuted")
CALIPER=.15


def apply_penalty(score, measured, deduction):
    output = score.copy()
    output[measured] -= deduction
    return output


def pair_indices(score, label, measured, cutoff):
    valid = (score>=cutoff) & measured
    p = np.flatnonzero(valid & (label=="tp"))
    n = np.flatnonzero(valid & (label=="explicit_nonship"))
    delta = np.abs(score[p,None]-score[n][None,:])
    allowed = delta <= CALIPER
    u,v = linear_sum_assignment(np.where(allowed,delta,1000.))
    keep = allowed[u,v]
    return np.column_stack((p[u[keep]],n[v[keep]]))


def feat_rows(data,day):
    cache=data/HERE.name
    rows, role, weak, _ = model.prior.samples(day,data)
    group = np.r_[role.astype(int),np.full(len(weak["high"]),2)]
    query = np.vstack((rows,weak["high"]))
    with (np.load(cache/f"{day}_features.npz",allow_pickle=False) as f,
          np.load(data/"peak_aligned_identity"/f"{day}_blind.npz",allow_pickle=False) as z):
        np.testing.assert_array_equal(f["train_calls"],z["calls"])
        old=z["features"][:,:24].astype("f8")
        lookup={x.tobytes():i for i,x in enumerate(old)}
        assert len(lookup)==len(old)
        ix = np.array([lookup[v.tobytes()] for v in query])
        assert len(set(ix)) == len(ix)
        support=f["train_measured"][ix]
        eligible=ix[support]
        mat=f["train_features"][eligible]
        selected=f["train_calls"][eligible,0]
    return selected,mat,group[support],Counter(group.tolist())


def matrix(base, features, variant):
    source = np.zeros((len(base),4),"f4") if variant=="scalar" else features[:,ARMS.index(variant)-1]
    return np.column_stack((base,source)).astype("f4")


def fit(data,cutoff):
    raw=[feat_rows(data,n) for n in model.prior.EARLY]
    points=np.concatenate([x[0] for x in raw])
    rst=np.vstack([x[1] for x in raw])
    group=np.concatenate([x[2] for x in raw])
    y=torch.from_numpy(group)
    base=torch.from_numpy(points.astype("f4"))
    boat=(base>=cutoff)&(y==1)
    nonship=(base>=cutoff)&(y==0)
    assert nonship.any() and boat.any() and (y==2).any()
    band=torch.minimum((base[boat]-cutoff)/2, torch.full_like(base[boat],.10))
    def objective(z,unused_roles,unused_method,unused_pairs):
        keep = F.softplus((cutoff+band-z[boat])/.15).mean()
        suppress = F.softplus((z[nonship]-cutoff+.10)/.15).mean()
        return (8*keep+suppress)/9
    words, parameters = {}, {}
    for arm in ARMS:
        source=matrix(points,rst,arm)
        ctr,scale=source.mean(0),np.maximum(source.std(0),.1)
        x=torch.from_numpy(model.standardize(source,ctr,scale))
        parameters[arm+"_center"]=ctr
        parameters[arm+"_scale"]=scale
        words[arm]={}
        for seed in model.SEEDS:
            values,receipt=model.fit(x,base,y,arm,None,seed,primary=objective)
            parameters.update({f"{arm}_{seed}_{k}":v for k,v in values.items()})
            words[arm][str(seed)]=receipt
    np.savez(data/HERE.name/"weights.npz",**parameters)
    model.prior.put("training.json",dict(original_by_day={d:x[3] for d,x in zip(model.prior.EARLY,raw)},
        measured_by_day={d:Counter(x[2].tolist()) for d,x in zip(model.prior.EARLY,raw)},
        all_roles_supported=Counter(group.tolist()),active_vessels=int(boat.sum()),
        active_explicit_nonships=int(nonship.sum()),old_cutoff=cutoff,architectures=words,
        weak_only_for_regularization=True,updates=model.UPDATES,seeds=model.SEEDS))


def score_day(data,day):
    cache=data/HERE.name
    diagnostics={}
    with (np.load(cache/f"{day}_features.npz",allow_pickle=False) as v,
          np.load(cache/"weights.npz",allow_pickle=False) as model_data):
        for scope in (("full",) if day in model.prior.EARLY else ("full","sub")):
            calls=v[scope+"_calls"]
            np.testing.assert_array_equal(calls,model.original(day,data,scope))
            measured=v[scope+"_measured"]
            values=v[scope+"_features"]
            variants={"ordinary":calls}
            for arm in ARMS:
                prepared=matrix(calls[measured,0],values[measured],arm)
                x=model.standardize(prepared,model_data[arm+"_center"],model_data[arm+"_scale"])
                delta=np.mean([model.MAX_PENALTY*expit(model.predict(x,model_data,arm,seed))
                               for seed in model.SEEDS],axis=0)
                assert np.all((delta>=0)&(delta<=model.MAX_PENALTY))
                score=apply_penalty(calls[:,0],measured,delta)
                np.testing.assert_array_equal(score[~measured],calls[~measured,0])
                sorting=np.argsort(-score,kind="stable")
                variants[arm]=np.column_stack((score[sorting],calls[sorting,1:]))
                np.testing.assert_array_equal(variants[arm][np.argsort(sorting),1:],calls[:,1:])
            suffix="" if scope=="full" else "_sub"
            np.savez_compressed(cache/f"{day}{suffix}_calls.npz",**variants)
            diagnostics[scope]=dict(total=len(calls),measured=int(measured.sum()),
                                    fallback=int((~measured).sum()))
    info=model.prior.get(HERE.parent/"candidate_background_control"/f"scan_{day}.json")
    model.prior.put(f"scan_{day}.json",dict(info,common_annulus_support=diagnostics))


def compare_pairs(data,cutoff):
    cache=data/HERE.name
    outcome={}
    for day in model.prior.LATER:
        sets,aff,inv = model.SCORE.reference_sets(day,data)
        summary={}
        for scope,domain,suffix in (("full","full_supported",""),("sub","external_supported","_sub")):
            refs,_ = sets[domain]
            with (np.load(cache/f"{day}_features.npz",allow_pickle=False) as v,
                  np.load(cache/f"{day}{suffix}_calls.npz",allow_pickle=False) as c):
                base=c["ordinary"]
                measured=v[scope+"_measured"]
                roles=model.SCORE.mark(base,refs,aff,inv)
                np.testing.assert_array_equal([key for key,_ in roles],base[:,0])
                label=np.array([kind for _,kind in roles])
                pairs=pair_indices(base[:,0],label,measured,cutoff)
                p,n=pairs.T
                assert len(np.unique(p))==len(p) and len(np.unique(n))==len(n)
                old=np.lexsort((base[:,2],base[:,1]))
                arms={}
                for arm in c.files:
                    current=c[arm]
                    ix=np.lexsort((current[:,2],current[:,1]))
                    np.testing.assert_array_equal(current[ix,1:],base[old,1:])
                    score=current[ix,0][np.argsort(old)]
                    assert np.all(score<=base[:,0])
                    np.testing.assert_array_equal(score[~measured],base[~measured,0])
                    delta=score[p]-score[n]
                    arms[arm]=dict(ship_scores_higher=int(np.sum(delta>0)),ties=int(np.sum(delta==0)))
                dist=abs(base[p,0]-base[n,0])
                summary[scope]=dict(n=len(p),median_original_gap=float(np.median(dist)) if len(dist) else None,
                                    score_outcomes=arms)
        outcome[day]=summary
    model.prior.put("paired.json",dict(pair_caliper=CALIPER,nominal_uses_base_cutoff=cutoff,
        same_date_pairs_one_to_one=True, by_day=outcome))


def run(stage,data):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model.SCORE.HERE=model.prior.HERE=bridge.HERE=HERE
    cutoff=model.prior.get(HERE.parent/"dense_polar_channels"/"thresholds.json")["locks"]["aligned"]["cal_recall80"]
    if stage=="calibrate":
        fit(data,cutoff)
        for day in model.prior.EARLY: score_day(data,day)
        model.SCORE.calibrate(data)
        return
    lock=HERE/"thresholds.json"
    digest=hashlib.sha256(lock.read_bytes()).hexdigest()
    assert model.prior.get(lock)["ships"]==88
    for day in model.prior.LATER: score_day(data,day)
    model.SCORE.evaluate(data)
    bridge.common_threshold(data,cutoff)
    compare_pairs(data,cutoff)
    assert hashlib.sha256(lock.read_bytes()).hexdigest()==digest


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("calibrate","evaluate"))
    cli.add_argument("data",type=Path)
    args=cli.parse_args()
    run(args.stage,args.data)

