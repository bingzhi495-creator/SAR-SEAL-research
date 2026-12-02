"""Train fixed-capacity source-only two-head classifiers with explicit controls for negative-class semantics."""
import argparse
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
MODES=("hierarchical","merged","shuffled_negative_types")
SEEDS=(11,29,47)

def network():
    return nn.Sequential(nn.Conv2d(1,8,3),nn.ReLU(),nn.Flatten(),nn.Linear(8,2))

def scores(net,x):
    with torch.no_grad():
        return net(torch.from_numpy(np.ascontiguousarray(x[:,None]))).sigmoid().prod(dim=1).numpy()

def schedule(fit,seed,expected):
    x,y,scene,weak,wscene=fit
    rng=np.random.default_rng(seed)
    extra=np.random.default_rng(seed+800000)
    buckets={s:np.flatnonzero(wscene==s) for s in np.unique(scene)}
    counts=Counter();order=sha256();xs=[];ys=[];strata=[]
    for _ in range(192):
        ix=rng.integers(0,len(y),32)
        aug=int(rng.integers(8));order.update(np.r_[ix,aug].astype("<i8").tobytes())
        batch=x[ix].copy();labels=y[ix].astype("i8").copy()
        for j,i in enumerate(ix):
            if y[i]:
                counts["positive"]+=1
                continue
            counts["negative_slots"]+=1
            if counts["negative_slots"]%2==0 and len(buckets[scene[i]]):
                batch[j]=weak[extra.choice(buckets[scene[i]])]
                labels[j]=2;counts["weak_background"]+=1
            else:counts["explicit_nonship"]+=1
        batch=np.rot90(batch,aug%4,axes=(-2,-1))
        if aug>=4:batch=batch[...,::-1]
        xs.append(np.ascontiguousarray(batch[:,None]));ys.append(labels);strata.append(scene[ix])
    assert all(counts[k]==expected["presentations"][k] for k in counts)
    assert order.hexdigest()==expected["sample_and_augmentation_order_sha256"]
    labels=np.concatenate(ys);shuffled=labels.copy();scenes=np.concatenate(strata)
    random=np.random.default_rng(20261204+seed)
    for g in np.unique(scenes):
        selected=np.flatnonzero((scenes==g)&(labels!=1))
        shuffled[selected]=labels[random.permutation(selected)]
        assert Counter(shuffled[selected])==Counter(labels[selected])
    assert np.array_equal(labels==1,shuffled==1)
    return torch.from_numpy(np.stack(xs)),torch.from_numpy(labels.reshape(-1,32)),torch.from_numpy(shuffled.reshape(-1,32)),dict(counts)

def fit_one(seed,mode,inputs,labels,shuffled):
    torch.manual_seed(seed)
    net=network()
    digest=sha256(b"".join(p.detach().numpy().tobytes() for p in net.parameters())).hexdigest()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0001)
    trace=[]
    for i,x in enumerate(inputs):
        z=net(x)
        target=(shuffled if mode=="shuffled_negative_types" else labels)[i]
        ship=(target==1).float()
        if mode=="merged":
            loss=F.binary_cross_entropy(z.sigmoid().prod(1),ship)
        else:
            obj=(target!=2).float()
            gate=F.binary_cross_entropy_with_logits(z[:,0],obj,reduction="none")
            identity=F.binary_cross_entropy_with_logits(z[:,1],ship,reduction="none")
            loss=(gate+obj*identity).mean()
        optimizer.zero_grad();loss.backward();optimizer.step()
        trace.append(float(loss.detach()))
    return net.eval(),digest,float(np.mean(trace[-16:]))

def main(project,data):
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project);os.environ["SAR_RD_DATA_ROOT"]=str(data)
    sys.path.insert(0,str(HERE.parent/"coarse_sea_training"))
    from train import features,describe,prior,read
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    fit,(hold,hy,days)=features()
    reference=read(project/"source_sea_background/source.json")["models"]["sea_background"]["seeds"]
    cal=np.isin(days,["20200427","20200527"])
    cache=data/HERE.name;cache.mkdir(exist_ok=True)
    score_by={m:[] for m in MODES};info={}
    for seed in SEEDS:
        inp,y,n,counts=schedule(fit,seed,reference[str(seed)])
        digests=[];losses={}
        for mode in MODES:
            net,digest,loss=fit_one(seed,mode,inp,y,n)
            digests.append(digest);losses[mode]=loss
            torch.save(net.state_dict(),cache/f"{mode}_{seed}.pt")
            score_by[mode].append(scores(net,hold))
        assert len(set(digests))==1
        info[str(seed)]=dict(presentations=counts,shuffled_negative_slots=int((n!=y).sum()),common_initial_sha256=digests[0],
                            mean_loss_last_16=losses)
    results={}
    for mode,values in score_by.items():
        individual={}
        for s,p in zip(SEEDS,values):
            cut=prior.select_threshold(hy[cal],p[cal].astype(float))
            individual[str(s)]=describe(hy,p.astype(float),cal,cut)
        p=np.mean(values,axis=0).astype(float);cut=prior.select_threshold(hy[cal],p[cal])
        results[mode]=dict(**describe(hy,p,cal,cut),by_seed=individual)
    import json
    (HERE/"source.json").write_text(json.dumps(dict(training_scenes=9,source_known_ships=286,
        source_explicit_nonships=216,source_weak_sea=576,calibration_days=["20200427","20200527"],
        held_source_day="20200620",seeds=list(SEEDS),steps=192,batch=32,parameters=sum(p.numel() for p in network().parameters()),
        uses_target_for_training=False,inputs_identical_across_arms=True,schedules=info,results=results),
        indent=2,allow_nan=False)+"\n",encoding="utf8")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    args=p.parse_args();main(args.project,args.data)
