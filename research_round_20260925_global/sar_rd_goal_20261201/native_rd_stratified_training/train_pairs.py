"""Compare pairings on the same sample exposures in historical development RD crops."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"native_rd_crop_classification"))
from fit import DAYS, SEEDS, Net, evaluate, partitions

ROUTES=("within", "cross", "bce", "shuffled")


def write(p, val):
    p.write_text(json.dumps(val,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def cycling(values,rng):
    while True:
        yield from rng.permutation(values)


def schedule(day, sw, y, train, seed):
    names=sorted(set(zip(day[train],sw[train])))
    pools={}
    groups={}
    for d,w in names:
        idx=np.flatnonzero((day==d)&(sw==w))
        groups[d,w]=dict(ship=int(y[idx].sum()),nonship=int(len(idx)-y[idx].sum()))
        if np.unique(y[idx]).size==2:
            pools[d,w]=(idx[y[idx]==1],idx[y[idx]==0])
    assert len(pools)==13
    rng=np.random.default_rng(seed+3124)
    null_rng=np.random.default_rng(seed+14119)
    pseudo=y.copy()
    streams=[]
    for key, (positive,negative) in pools.items():
        ix=np.sort(np.r_[positive,negative])
        pseudo[ix]=null_rng.permutation(y[ix])
        assert np.bincount(pseudo[ix],minlength=2).tolist()==np.bincount(y[ix],minlength=2).tolist()
        streams.append((cycling(positive,rng),cycling(negative,rng)))
    steps=[]; count=Counter(); relation=Counter()
    for step in range(120):
        target=[*range(13),*((3*step+np.arange(3))%13)]
        gg=np.asarray(sorted(target))
        pi=np.array([next(streams[g][0]) for g in gg])
        ni=np.array([next(streams[g][1]) for g in gg])
        rot=np.roll(np.arange(16),int(np.bincount(gg).max()))
        assert len(np.unique(rot))==16 and np.all(gg!=gg[rot])
        assert np.array_equal(np.sort(ni),np.sort(ni[rot]))
        assert np.all(y[pi]==1) and np.all(y[ni]==0)
        assert np.all(day[pi]==day[ni]) and np.all(sw[pi]==sw[ni])
        oracle=(1+pseudo[pi]-pseudo[ni])*.5
        relation.update(oracle.tolist()); count.update(gg.tolist())
        steps.append((pi,ni,rot,oracle))
    vp=np.concatenate([x[0] for x in steps]);vn=np.concatenate([x[1] for x in steps])
    for i,key in enumerate(pools):
        arr=np.r_[vp,vn]
        counts=Counter(arr[(day[arr]==key[0])&(sw[arr]==key[1])])
        expected=np.r_[pools[key][0],pools[key][1]]
        assert set(counts)==set(expected)
        groups[key].update(pair_slots_per_seed=count[i],
            min_max_ship_exposures=[min(counts[k] for k in pools[key][0]),max(counts[k] for k in pools[key][0])],
            min_max_nonship_exposures=[min(counts[k] for k in pools[key][1]),max(counts[k] for k in pools[key][1])])
    all_used=np.unique(np.r_[vp,vn])
    qa=dict(unique_ship=int(len(np.unique(vp))),unique_nonship=int(len(np.unique(vn))),
        within_pairs=len(vp),cross_changed_group=int(sum(np.count_nonzero(
            (day[n]!=day[n[r]])|(sw[n]!=sw[n[r]])) for _,n,r,_ in steps)),
        fixed_null_instances_changed=int((y[all_used]!=pseudo[all_used]).sum()),
        fixed_null_pair_target={str(k):v for k,v in sorted(relation.items())},
        group_support={d+"_IW"+w:v for (d,w),v in groups.items()})
    return steps,qa


def pair_score(y, scores):
    from scipy.stats import rankdata
    cls=y.astype(bool)
    p=int(cls.sum()); n=int(len(y)-p)
    if not p*n:
        return p,n,0.
    # Tie-corrected Mann–Whitney U.
    u=rankdata(scores,method="average")[cls].sum()-p*(p+1)/2
    return p,n,float(u)


def stratified(z, score, mask):
    rows={};num=den=0; aucs=[]
    day,sw,y=z["day"],z["swath"],z["y"]
    for d,w in sorted(set(zip(day[mask],sw[mask]))):
        choose=mask&(day==d)&(sw==w)
        p,n,u=pair_score(y[choose],score[choose])
        den+=p*n;num+=u
        v=u/(p*n) if p*n else None
        if v is not None: aucs.append(v)
        rows[d+"_IW"+w]=dict(ship=p,nonship=n,pairs=p*n,auc=v)
    return dict(usable_groups=len(aucs),within_pairs=den,auc_pair_weighted=num/den if den else None,
        auc_equal_groups=float(np.mean(aucs)) if aucs else None,groups=rows)


def fit_route(x, steps, seed, route):
    torch.manual_seed(seed)
    net=Net()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    tensor=torch.from_numpy(x[:,None])
    soft_diff=[]; linear_diff=[]
    for pi,ni,rot,pseudo in steps:
        out=net(tensor[np.r_[pi,ni]])
        pos,neg=out.chunk(2)
        margin=pos-neg
        cross=pos-neg[rot]
        a=F.softplus(-margin).mean()
        b=F.softplus(-cross).mean()
        soft_diff.append(abs(float((a-b).detach())))
        linear_diff.append(abs(float((margin.mean()-cross.mean()).detach())))
        if route=="within":loss=a
        elif route=="cross":loss=b
        elif route=="bce":
            loss=F.binary_cross_entropy_with_logits(out,torch.cat([torch.ones_like(pos),torch.zeros_like(neg)]))
        else:
            assert route=="shuffled"
            loss=F.binary_cross_entropy_with_logits(margin,torch.from_numpy(pseudo.astype("f4")))
        opt.zero_grad();loss.backward();opt.step()
    with torch.inference_mode():
        net.eval()
        score=torch.cat([net(t).sigmoid() for t in tensor.split(64)]).numpy()
    assert max(soft_diff)>1.e-6
    return score,dict(max_abs_linear_pair_mean_difference=max(linear_diff),
        steps_abs_softplus_difference_above_1e_7=int(np.sum(np.array(soft_diff)>1.e-7)),
        mean_abs_softplus_difference=float(np.mean(soft_diff)),max_abs_softplus_difference=max(soft_diff))


def main(cohort,cache,output):
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    out={}; schedules={}; checks={}
    preds={}
    with np.load(cohort,allow_pickle=False) as z:
        x,y,day,sw=z["x"],z["y"],z["day"],z["swath"]
        train,cal,later,far=partitions(z)
        assert len(y)==531 and later.sum()==154 and far.sum()==83
        for seed in SEEDS:
            steps, schedules[seed]=schedule(day,sw,y,train,seed)
            for r in ROUTES:
                score, checks[r+"_"+str(seed)]=fit_route(x,steps,seed,r)
                preds[r+"_"+str(seed)]=score
                print(seed,r,flush=True)
        for r in ROUTES:
            arr=np.array([preds[r+"_"+str(s)] for s in SEEDS],dtype="f8")
            preds[r]=arr.mean(axis=0)
        for r,s in preds.items():
            base=evaluate(z,s)
            groups={k:base["groups"][k] for k in ("train","calibration","later","later_far",*DAYS[7:])}
            splitm={"later":later,"later_far":far}
            splitm.update({d:day==d for d in DAYS[7:]})
            out[r]=dict(calibrated_cut=base["calibrated_cut"],groups=groups,
                stratified={k:stratified(z,s,m) for k,m in splitm.items()})
        np.savez(cache/"scores.npz",**preds)
    write(output,dict(steps=120,pairs_per_batch=16,params=sum(v.numel() for v in Net().parameters()),
        training=schedules,per_step_repairing_check=checks,results=out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ["cohort","cache","output"]:p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args();a.cache.mkdir(parents=True,exist_ok=True)
    main(a.cohort,a.cache,a.output)
