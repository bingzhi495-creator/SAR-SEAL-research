"""Matched two-seed dense-detector fits with detached, exclusive center assignment."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"dense_ssl_probe"))
from inputs import schedule
from train_scan import EARLY, SEEDS, C, adapt, model, get, put

ARMS = ("ordinary", "along", "cross")


def eligible_sites(identity, mask, offsets):
    """Each noncentral site has at most one owner; originals cannot change owners."""
    height,width=identity.shape
    centers=np.argwhere((identity==1)&mask)
    proposals=defaultdict(list)
    for i,(r,c) in enumerate(centers):
        for rank,(dr,dc) in enumerate(offsets):
            y,x=r+dr,c+dc
            if 0<=y<height and 0<=x<width and mask[y,x]:
                if rank==0 or identity[y,x]==-1:
                    proposals[(y,x)].append((dr*dr+dc*dc,i,rank))
    table=np.full((len(centers),len(offsets)),-1,np.int64)
    for (y,x),choices in proposals.items():
        _,i,rank=min(choices)
        table[i,rank]=y*width+x
    assert np.array_equal(table[:,0],centers[:,0]*width+centers[:,1])
    values=table[table>=0]
    assert len(values)==len(np.unique(values))
    return table


def shifted(heat, scores, window_ids, eligible):
    moved=heat.clone()
    corrected=Counter()
    for j,window in enumerate(window_ids):
        choices=eligible[window]
        if not choices.numel():
            continue
        with torch.no_grad():
            logits=scores[j,0].detach().reshape(-1)
            pref=logits[choices.clamp_min(0)].masked_fill(choices<0,float("-inf"))
            idx=pref.argmax(dim=1)
            chosen=choices.gather(1,idx[:,None])[:,0]
            orig=choices[:,0]
            src=heat[j,0].reshape(-1)
            dst=moved[j,0].reshape(-1)
            dst[orig]=src[chosen]
            dst[chosen]=src[orig]
            assert torch.equal(dst[chosen],torch.ones_like(dst[chosen]))
            corrected.update(int(k) for k in idx.cpu().tolist())
    return moved,corrected


def fit(data):
    adapt.gpu_setup()
    t0=time.perf_counter()
    cache=data/HERE.name
    cache.mkdir(exist_ok=True)
    axes=get(HERE/"geometry.json")
    tables=defaultdict(list)
    eligible={k:[] for k in ARMS[1:]}
    capacity={}; counts=[]
    for day in EARLY:
        with np.load(data/"dense_polar_channels"/f"{day}_patches.npz") as raw:
            q={k:raw[k] for k in ("target","mask","vh","vv")}
        with np.load(data/"dense_identity_heads"/f"{day}_targets.npz") as f:
            ids=f["identity"]
        assert np.array_equal(ids==1,(q["target"]==1)&q["mask"])
        counts.append((ids==1).sum((1,2)))
        by_arm={}
        for arm in eligible:
            offsets=np.asarray(axes[day][f"{arm}_cells"],int)
            bags=[eligible_sites(i,m,offsets) for i,m in zip(ids,q["mask"])]
            n=np.concatenate([(b>=0).sum(1) for b in bags])
            by_arm[arm]=dict(ships=len(n),available_sites_histogram={int(k):int(v) for k,v in Counter(n).items()})
            eligible[arm].extend(torch.as_tensor(b,device="cuda") for b in bags)
        capacity[day]=dict(train_windows=len(ids),known_ships=int((ids==1).sum()),
            known_nonship_centers_protected=int((ids==0).sum()),arms=by_arm)
        for k,v in q.items():
            tables[k].append(v)
    arrays={k:torch.from_numpy(np.concatenate(items)[:,None]).cuda() for k,items in tables.items()}
    del tables
    results={}
    for seed in SEEDS:
        window_ids,signature=schedule(counts,seed)
        for arm in ARMS:
            torch.manual_seed(seed)
            _,net=model(data,seed,torch)
            net=net.cuda().train()
            opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
            offsets=Counter();losses=[]
            for ids in window_ids:
                x=torch.cat((arrays["vh"][ids],arrays["vv"][ids]),dim=1)
                heat,mask=arrays["target"][ids],arrays["mask"][ids]
                logits=net(x)[:,:,C:-C,C:-C]
                if arm!="ordinary":
                    new_heat,changed=shifted(heat,logits,ids,eligible[arm])
                    # All four windows retain the multiplicities of their spatial labels.
                    assert torch.equal(torch.sort(heat.flatten(1),dim=1).values,
                                       torch.sort(new_heat.flatten(1),dim=1).values)
                    heat=new_heat
                    offsets.update(changed)
                p=logits.sigmoid()
                positive=(heat==1)&mask
                neg=F.softplus(logits)*p.square()*(1-heat)**4
                pos=F.softplus(-logits)*(1-p).square()*positive
                loss=((neg*mask).sum()+pos.sum())/positive.sum().clamp_min(1)
                opt.zero_grad();loss.backward();opt.step()
                losses.append(float(loss.detach()))
            key=f"{arm}_{seed}"
            weights=net.state_dict()
            ref=None
            if arm=="ordinary":
                historical=torch.load(data/"dense_polar_channels"/f"aligned_{seed}.pt",map_location="cpu")
                ref=max(float((v.cpu()-historical[k]).abs().max()) for k,v in weights.items())
                assert ref==0,ref
            torch.save(weights,cache/f"{key}.pt")
            exposed=int(np.concatenate(counts)[window_ids].sum())
            if arm!="ordinary":
                assert sum(offsets.values())==exposed
            records={str(k):v for k,v in sorted(offsets.items())}
            results[key]=dict(center_presentations=exposed,assigned_candidate_index_histogram=records,
                moved_center_presentations=exposed-offsets[0] if arm!="ordinary" else 0,
                exact_schedule_sha256=signature,ordinary_prior_max_parameter_difference=ref,
                mean_first8_loss=float(np.mean(losses[:8])),mean_last8_loss=float(np.mean(losses[-8:])))
            put(HERE/"training.json",dict(conditions=ARMS,seeds=list(SEEDS),steps=96,batch=4,measurements=capacity,
                parameters=sum(p.numel() for p in net.parameters()),fits=results,hardware=torch.cuda.get_device_name(),
                elapsed_seconds=time.perf_counter()-t0))
            print(key,results[key]["moved_center_presentations"],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    fit(parser.parse_args().data)

