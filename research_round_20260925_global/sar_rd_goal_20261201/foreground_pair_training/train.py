"""Keep the central 400 m; exchange the surrounding power with label-independent, same-day donors."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/"paired_semantic_space"
sys.path.insert(0,str(PRIOR))
import fit

ARMS=("focused_mix","different_donors","shared_donor")
CENTER=np.s_[6:26,6:26]


def rank(v):
    flat=v.reshape(len(v),-1)
    return ((rankdata(flat,axis=1,method="average")-.5)*(2/flat.shape[1])-1).astype("f4").reshape(v.shape)


def donor_schedule(days,batches,seed):
    rng=np.random.default_rng([20261203,749,seed])
    pairs=[]
    for ids,_ in batches:
        same,other=[],[]
        for i in ids:
            viable=np.flatnonzero(days==days[i])
            f,r=rng.choice(viable[viable!=i],2,replace=False)
            same.append(f);other.append(r)
        pairs.append((np.array(same),np.array(other)))
    return pairs


def mix(power,ids,donors):
    out=power[donors].copy()
    out[:,6:26,6:26]=power[ids,6:26,6:26]
    return torch.from_numpy(rank(out)).unsqueeze(1)


def make_batches(images,days,labels,seed):
    batches,valid,_=fit.schedule(labels,days,seed)
    donors=donor_schedule(days,batches,seed)
    ready=[];exposures=Counter();donor_roles=Counter()
    for (ids,aug),(shared,other) in zip(batches,donors):
        assert np.all(shared!=ids) and np.all(other!=ids) and np.all(shared!=other)
        assert np.array_equal(days[ids],days[shared]) and np.array_equal(days[ids],days[other])
        data=[mix(images["focused"],ids,shared),mix(images["rd"],ids,other),mix(images["rd"],ids,shared)]
        data=[fit.augment(v,np.arange(len(ids)),aug) for v in data]
        ready.append((*data,torch.from_numpy(labels[ids]).float(),torch.from_numpy(valid[ids])))
        for index,f,r in zip(ids,shared,other):
            day=fit.TRAIN[days[index]]
            exposures[day,"classification"]+=1
            exposures[day,"pair_loss"]+=int(valid[index])
            donor_roles[day,"focused_donor_same_label"]+=int(labels[index]==labels[f])
            donor_roles[day,"different_rd_donor_same_label"]+=int(labels[index]==labels[r])
    stats={}
    for i,day in enumerate(fit.TRAIN):
        group=days==i
        stats[day]=dict(all_unique_centers=int(group.sum()),unique_in_contrast=int((group&valid).sum()),
                        classification_exposures=exposures[day,"classification"],
                        contrast_exposures=exposures[day,"pair_loss"],
                        focused_donor_same_label=donor_roles[day,"focused_donor_same_label"],
                        different_rd_donor_same_label=donor_roles[day,"different_rd_donor_same_label"])
    return ready,stats


def run(data):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    cache=data/HERE.name
    assert (HERE/"admission.json").exists()
    blobs=[]
    for d in fit.TRAIN:
        with np.load(cache/"linear"/(d+".npz")) as z:
            blobs.append({k:z[k] for k in ("focused","rd","y")})
    imgs={k:np.concatenate([z[k] for z in blobs]) for k in ("focused","rd")}
    y=np.concatenate([z["y"] for z in blobs]).astype("i8")
    days=np.repeat(np.arange(len(blobs)),[len(z["y"]) for z in blobs])
    assert len(y)==377 and y.sum()==208
    rec={};exposure={}
    for seed in fit.SEEDS:
        batch,exposure[seed]=make_batches(imgs,days,y,seed)
        rec[seed]={}
        for arm in ARMS:
            torch.manual_seed(seed)
            net=fit.Encoder()
            opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
            history=[]
            for focus,distinct,shared,labels,eligible in batch:
                logits,emb=net(focus)
                primary=F.binary_cross_entropy_with_logits(logits,labels)
                contrast=primary.new_zeros(())
                if arm!="focused_mix":
                    rd=distinct if arm=="different_donors" else shared
                    _,f=net(rd[eligible])
                    sim=emb[eligible]@f.T/.15
                    target=torch.arange(len(f))
                    contrast=(F.cross_entropy(sim,target)+F.cross_entropy(sim.T,target))/2
                opt.zero_grad()
                (primary+.25*contrast).backward()
                opt.step()
                history.append([primary.item(),contrast.item()])
            torch.save(net.state_dict(),cache/f"{arm}_{seed}.pt")
            rec[seed][arm]=dict(first16=np.mean(history[:16],axis=0).tolist(),last16=np.mean(history[-16:],axis=0).tolist())
            print(seed,arm,flush=True)
        del batch
    fit.save(HERE/"training.json",dict(parameters=sum(p.numel() for p in fit.Encoder().parameters()),
             steps=128,batch=32,seeds=fit.SEEDS,source_dates=fit.TRAIN,exposures=exposure,train_losses=rec,
             training_inputs="linear-power composition before whole-window tie-aware ranks"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);run(p.parse_args().data)
