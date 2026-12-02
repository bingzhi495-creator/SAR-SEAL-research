"""Fit center detection with an optional direction-preserving focused-SAR rank loss."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"dense_ssl_probe"))
from inputs import schedule
from train_scan import EARLY,SEEDS,C,adapt,get,put,model

ARMS=("ordinary","aligned_rank","rotated_rank")
RADII=(1,2,4,5,8)
ds=np.stack(np.mgrid[-2:3,-2:3],axis=-1).reshape(25,2)
RING_ID=np.sum(ds**2,axis=1)
PAIRS=np.array([(i,j,k) for k,sq in enumerate(RADII) for i,j in combinations(np.flatnonzero(RING_ID==sq),2)])
LEFT,RIGHT,GROUP=PAIRS.T

def direction_targets(grid):
    flat=grid.ravel()
    signs=np.sign(flat[LEFT]-flat[RIGHT])
    weights=np.zeros(signs.shape,dtype=np.float32)
    counts=[]
    for k in range(5):
        use=(GROUP==k)&(signs!=0)
        n=int(use.sum())
        counts.append(n)
        if n:
            weights[use]=1/n
    ncircles=sum(n>0 for n in counts)
    if ncircles:
        weights/=ncircles
    return signs.astype(np.float32),weights,counts

def register(data):
    x=[];centers=[]; per_window=[]; targets={k:[] for k in ARMS[1:]}
    stats={}; contrasts=Counter()
    off=0
    for date in EARLY:
        with np.load(data/"dense_polar_channels"/f"{date}_patches.npz") as z:
            batch={k:z[k] for k in ("vh","vv","target","mask")}
        with np.load(data/"dense_identity_heads"/f"{date}_targets.npz") as z:
            ident=z["identity"]
        focus=np.load(data/"paired_dense_teacher"/f"focused_{date}.npy",mmap_mode="r")
        assert focus.shape==batch["vh"].shape and np.array_equal(ident==1,(batch["target"]==1)&batch["mask"])
        assert ((ident>=0)&~batch["mask"]).sum()==0
        centers.append((ident==1).sum((1,2)))
        by_day=Counter()
        for i,(ids,mask) in enumerate(zip(ident,batch["mask"])):
            f=focus[i,C:-C,C:-C]
            assert f.shape==mask.shape
            hits=[]
            for y,q in np.argwhere(ids==1):
                by_day["known_ships"]+=1
                if y<12 or q<12 or y+12>=mask.shape[0] or q+12>=mask.shape[1]:
                    by_day["excluded_patch_edge"]+=1
                    continue
                sl=np.s_[y-12:y+13,q-12:q+13]
                if not mask[sl].all():
                    by_day["excluded_partial_training_mask"]+=1
                    continue
                if (ids[sl]>=0).sum()!=1:
                    by_day["excluded_other_explicit_reference"]+=1
                    continue
                window=f[sl]
                cells=window.reshape(5,5,5,5).transpose(0,2,1,3).reshape(25,25)
                scores=np.sort(cells,axis=1)[:,-5:].mean(axis=1).reshape(5,5)
                # Independent 2-D slicing catches swaps of physical row and column directions.
                direct=np.array([[np.mean(np.sort(window[5*r:5*r+5,5*c:5*c+5].ravel())[-5:])
                                  for c in range(5)] for r in range(5)])
                np.testing.assert_array_equal(scores,direct)
                rotated=np.rot90(scores)
                for sq in RADII:
                    sel=RING_ID==sq
                    np.testing.assert_array_equal(np.sort(scores.ravel()[sel]),np.sort(rotated.ravel()[sel]))
                true,w1,n1=direction_targets(scores)
                wrong,w2,n2=direction_targets(rotated)
                assert n1==n2
                if not sum(n1):
                    by_day["excluded_no_unequal_direction"]+=1
                    continue
                by_day["eligible_known_ships"]+=1
                by_day["usable_direction_pairs"]+=sum(n1)
                contrasts["all_pairs"]+=len(true)
                contrasts["opposite_preference"]+=int(np.sum(true*wrong<0))
                contrasts["unchanged_preference"]+=int((true==wrong).sum())
                hits.append((off,int(y),int(q)))
                off+=1
                for arm,sg,w in (("aligned_rank",true,w1),("rotated_rank",wrong,w2)):
                    targets[arm].append(np.stack((sg,w)))
            per_window.append(hits)
        stats[date]=dict(by_day)
        x.append(batch)
    dev={k:torch.from_numpy(np.concatenate([part[k] for part in x])[:,None]).cuda() for k in x[0]}
    teachings={arm:torch.from_numpy(np.stack(v)).cuda() for arm,v in targets.items()}
    return dev,centers,per_window,teachings,stats,dict(contrasts)

def fit(data):
    adapt.gpu_setup()
    out=data/HERE.name
    out.mkdir(exist_ok=True)
    t0=time.perf_counter()
    arrays,centers,positions,teachings,admission,contrasts=register(data)
    put(HERE/"admission.json",dict(by_date=admission,teacher_direction_comparison=contrasts,
        per_ring_marginal_focus_scores_exact_after_rotation=True,independent_tile_aggregation_exact=True,
        unordered_pairs_by_squared_radius={int(sq):int((GROUP==i).sum()) for i,sq in enumerate(RADII)}))
    offsets=torch.arange(-12,13,device="cuda")
    left=torch.as_tensor(LEFT.copy(),device="cuda")
    right=torch.as_tensor(RIGHT.copy(),device="cuda")
    fits={}
    for seed in SEEDS:
        selected,signature=schedule(centers,seed)
        for arm in ARMS:
            torch.manual_seed(seed)
            _,net=model(data,seed,torch)
            net=net.cuda().train()
            opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
            total=Counter(); used=set(); history=[]
            for ix in selected:
                heat,mask=arrays["target"][ix],arrays["mask"][ix]
                logits=net(torch.cat((arrays["vh"][ix],arrays["vv"][ix]),1))[:,:,C:-C,C:-C]
                p=logits.sigmoid();positive=(heat==1)&mask
                neg=F.softplus(logits)*p.square()*(1-heat)**4
                pos=F.softplus(-logits)*(1-p).square()*positive
                main=((neg*mask).sum()+pos.sum())/positive.sum().clamp_min(1)
                points=[(k,j,y,c) for k,v in enumerate(ix) for j,y,c in positions[v]]
                total["all_supervised_center_presentations"]+=int(positive.sum())
                total["eligible_center_presentations"]+=len(points)
                aux=logits.new_zeros(())
                if points:
                    total["steps_with_eligible_ship"]+=1
                    used.update(j for _,j,_,_ in points)
                if points and arm!="ordinary":
                    k,j,y,c=torch.tensor(points,device="cuda").T
                    crop=logits[k[:,None,None],0,y[:,None,None]+offsets[None,:,None],c[:,None,None]+offsets[None,None,:]]
                    cells=crop.reshape(-1,5,5,5,5).permute(0,1,3,2,4).reshape(-1,25,25)
                    score=torch.topk(cells,5,dim=2).values.mean(2)
                    teacher=teachings[arm][j]
                    delta=score[:,left]-score[:,right]
                    aux=(F.softplus(-teacher[:,0]*delta)*teacher[:,1]).sum(1).mean()
                opt.zero_grad()
                (main+.5*aux).backward()
                opt.step()
                history.append((float(main.detach()),float(aux.detach())))
            key=f"{arm}_{seed}"
            expected=None
            state=net.cpu().state_dict()
            if arm=="ordinary":
                old=torch.load(data/"dense_polar_channels"/f"aligned_{seed}.pt",map_location="cpu")
                expected=max(float((a-old[k]).abs().max()) for k,a in state.items())
                assert expected==0
            torch.save(state,out/f"{key}.pt")
            fits[key]=dict(schedule_sha256=signature,baseline_old_parameter_max_difference=expected,
                support=dict(total),distinct_eligible_ships_presented=len(used),
                loss_primary_aux_first8=np.mean(history[:8],axis=0).tolist(),
                loss_primary_aux_last8=np.mean(history[-8:],axis=0).tolist())
            put(HERE/"training.json",dict(seeds=SEEDS,steps=96,batch=4,center_loss_weight=1.,
                directional_loss_weight=.5,parameters=sum(p.numel() for p in net.parameters()),fits=fits,
                elapsed_seconds=time.perf_counter()-t0,hardware=torch.cuda.get_device_name()))
            print(key,dict(total),len(used),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    fit(parser.parse_args().data)

