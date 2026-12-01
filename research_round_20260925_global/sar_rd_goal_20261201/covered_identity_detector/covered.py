"""Train identically initialized detectors with equal presentations of every confirmed July reference."""
import argparse
from pathlib import Path
import os
import sys
import hashlib
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
LEGACY=HERE.parent/"dense_identity_heads"
sys.path.insert(0,str(LEGACY))
from identity_data import EARLY,LATER,SEEDS,PAD,WIN,adapt,get,put,split,shuffle_labels
from network import make_model,fingerprint,ship_score
ARMS=("true","shuffled","objects","ships")
STOPS=(96,192)
FIXED=HERE/"covered_fixed_denominator"

def allocation(identities,seed):
    rng=np.random.default_rng(np.random.SeedSequence([seed,42719]))
    rounds=[]
    for _ in range(4):
        slots=[]
        offset=0
        for table in identities:
            seen=(table>=0).any((1,2))
            positive=np.flatnonzero(seen)
            blank=rng.choice(np.flatnonzero(~seen),96-len(positive),replace=False)
            selected=rng.permutation(np.r_[positive,blank])+offset
            slots.append(selected.reshape(48,2))
            offset+=len(table)
        rounds.append(np.column_stack(slots))
    return np.concatenate(rounds)

def tensor(values):
    return torch.from_numpy(np.concatenate(values)).cuda()

def setup(data):
    xx=[];masks=[];ships=[];objects=[];identity=[]
    for day in EARLY:
        with np.load(data/"dense_polar_channels"/(day+"_patches.npz")) as f:
            xx.append(np.stack([f[k] for k in ("vh","vv")],axis=1))
            masks.append(f["mask"][:,None]);ships.append(f["target"][:,None])
        with np.load(data/LEGACY.name/(day+"_targets.npz")) as f:
            objects.append(f["heat"][:,None]);identity.append(f["identity"])
        assert np.array_equal(ships[-1][:,0]==1,(identity[-1]==1)) or np.array_equal((ships[-1][:,0]==1)&masks[-1][:,0],identity[-1]==1)
        assert not ((identity[-1]>=0)&~masks[-1][:,0]).any()
    return tensor(xx),tensor(masks),tensor(ships),tensor(objects),identity

def load(data,arm,seed,step,device="cuda",fixed=False):
    if arm not in ARMS or seed not in SEEDS or step not in STOPS:raise ValueError("Unregistered branch")
    model=make_model(data,seed)
    folder=FIXED if fixed else HERE
    model.load_state_dict(torch.load(data/folder.name/f"{arm}_{seed}_{step}.pt",map_location="cpu",weights_only=True))
    return model.to(device).eval()

def train(data,fixed=False):
    adapt.gpu_setup()
    folder=FIXED if fixed else HERE
    cache=data/folder.name
    cache.mkdir(parents=True,exist_ok=True)
    x,mask,ship_target,obj_target,by_date=setup(data)
    ids=np.concatenate(by_date)
    fits={};seeds={}
    for seed in SEEDS:
        selected=allocation(by_date,seed)
        shuffle,permutation=shuffle_labels(ids,selected,len(by_date[0]),seed)
        digest=hashlib.sha256(selected.astype("<i8").tobytes()).hexdigest()
        stats={}
        for d,day in enumerate(EARLY):
            truth=by_date[d];off=0 if d==0 else len(by_date[0])
            known=(truth>=0).any((1,2))
            stats[day]={}
            for step in STOPS:
                ix=selected[:step].ravel()-off
                ix=ix[(ix>=0)&(ix<len(truth))]
                counts=np.bincount(ix,minlength=len(truth))
                assert np.all(counts[known]==step//48)
                rec={}
                for v,name in ((1,"ship"),(0,"nonship")):
                    freq=counts[np.where(truth==v)[0]]
                    rec[name]=dict(distinct=len(freq),presentations=int(freq.sum()),
                            minimum=int(freq.min()),maximum=int(freq.max()))
                stats[day][step]=dict(**rec,distinct_blank_windows=int(np.count_nonzero((counts>0)&~known)),
                        blank_window_presentations=int(counts[~known].sum()))
        seeds[seed]=dict(schedule_sha256=digest,dates=stats,label_permutation=permutation)
        init=None
        for arm in (ARMS[:2] if fixed else ARMS):
            net=make_model(data,seed).cuda().train()
            initial=fingerprint(net)
            if init is None:init=initial
            assert initial==init
            fit_identity=arm in ("true","shuffled")
            classes=torch.from_numpy((shuffle if arm=="shuffled" else ids)[:,None]).cuda()
            optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
            gradient_presentations=0
            minabs=float("inf");maxabs=0.
            losses=[]
            for step,index in enumerate(selected,1):
                obj,identity=net(x[index])
                obj=obj[:,:,PAD:PAD+WIN,PAD:PAD+WIN]
                identity=identity[:,:,PAD:PAD+WIN,PAD:PAD+WIN]
                valid=mask[index]
                target=(ship_target if arm=="ships" else obj_target)[index]
                cls=classes[index]
                pos=(target==1)&valid
                prob=obj.sigmoid()
                center=(F.softplus(-obj)*(1-prob).square()*pos+
                    F.softplus(obj)*prob.square()*(1-target)**4*valid).sum()/pos.sum().clamp_min(1)
                total=center
                if fit_identity:
                    identity.retain_grad()
                    known=cls>=0
                    bce=F.binary_cross_entropy_with_logits(identity,cls.clamp_min(0).to(identity.dtype),reduction="none")
                    denominator=(317/48.) if fixed else known.sum().clamp_min(1)
                    id_loss=(bce*known).sum()/denominator
                    total=total+id_loss
                optimizer.zero_grad();total.backward()
                if fit_identity:
                    g=identity.grad.abs()
                    assert torch.equal(g>0,known) and torch.isfinite(g).all()
                    if known.any():
                        minabs=min(minabs,float(g[known].min()));maxabs=max(maxabs,float(g[known].max()))
                    gradient_presentations+=int(known.sum())
                optimizer.step()
                losses.append([float(center),float(id_loss) if fit_identity else 0.])
                if step in ((192,) if fixed else STOPS):
                    if fit_identity:assert gradient_presentations==len(np.where(ids>=0)[0])*(step//48)
                    torch.save(net.state_dict(),cache/f"{arm}_{seed}_{step}.pt")
                    fits[f"{arm}_{seed}_{step}"]=dict(initial_sha256=initial,schedule_sha256=digest,
                        parameters=sum(p.numel() for p in net.parameters()),steps=step,
                        identity_logit_nonzero_presentations=gradient_presentations,
                        minimum_absolute_supervised_logit_gradient=minabs if fit_identity else None,
                        maximum_absolute_supervised_logit_gradient=maxabs if fit_identity else None,
                        mean_last_eight_center_and_identity_loss=np.mean(losses[-8:],axis=0).tolist())
            print(seed,arm,gradient_presentations,flush=True)
    put(folder/"training.json",dict(arms=ARMS[:2] if fixed else ARMS,seeds=seeds,fits=fits,batch_size=4,
            identity_loss_denominator=317/48. if fixed else "within-batch known centre count",
            same_physical_windows_and_initialization=True,actual_identity_gradients_checked_at_all_steps=True))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("--fixed",action="store_true")
    a=p.parse_args();train(a.data,a.fixed)

