"""Compare matched spatial negative weights for the published July dense RD detector."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage, signal

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PRIOR=ROOT/"ossdd_dense_adaptation"
sys.path.insert(0,str(PRIOR))
import adapt
from adapt import DAY,LATE,SEEDS,STEPS,CONTEXT,WIN,scan,get,put

START=("position","random")
METHODS=("plain","hard","matched")


def assign(actual,allowed,seed):
    labels,n=ndimage.label(actual,structure=np.ones((3,3),int))
    size=np.bincount(labels.ravel(),minlength=n+1)
    parts=ndimage.find_objects(labels)
    hard=np.zeros_like(actual)
    moved=np.zeros_like(actual)
    failed=0
    rng=np.random.default_rng(seed)
    for idx in sorted(range(1,n+1),key=lambda v:(-size[v],v)):
        loc=parts[idx-1]
        shape=labels[loc]==idx
        permitted=allowed&~moved
        number=signal.fftconvolve(permitted.astype("f4"),shape[::-1,::-1].astype("f4"),mode="valid")
        rr,cc=np.where(number>int(size[idx])-.5)
        if not len(rr):
            failed+=1
            continue
        pick=int(rng.integers(len(rr)))
        row,col=rr[pick],cc[pick]
        dest=np.s_[row:row+shape.shape[0],col:col+shape.shape[1]]
        assert permitted[dest][shape].all()
        moved[dest]|=shape
        hard[loc]|=shape
    assert hard.sum()==moved.sum() and not (hard&moved).any()
    return hard,moved,n,failed


def prepare(data):
    cache=data/HERE.name
    src=data/adapt.SOURCE.name/DAY
    scan.geolibs()
    _,entries,_,_=adapt.read_truth(DAY,data)
    by_tile=defaultdict(list)
    for role,_,r,c in entries:
        if adapt.split(r,c)=="train":
            by_tile[adapt.tile_name(r,c)].append((role,r,c))
    with np.load(data/PRIOR.name/"patches.npz") as p:
        known=p["mask"]
        targets=p["target"]
    hard=np.zeros_like(known)
    matched=np.zeros_like(known)
    center_counts=np.zeros(len(known),dtype=int)
    nwin=0
    counts=Counter()
    for name in get(src/"grid.json")["files"]:
        with np.load(src/name) as z:
            r0,c0=z["offset"]
            sr,sc,h,w=z["core"]
            r,c=r0+sr,c0+sc
            if adapt.split(r,c)!="train":
                continue
            rr,cc=np.ogrid[r:r+h,c:c+w]
            domain=z["domain"][sr:sr+h,sc:sc+w]&adapt.inside(rr,cc)
            if not domain.any():
                continue
            masks={k:np.zeros((h,w),bool) for k in ("ship","uncertain","nonship","train_nonship")}
            for role,ar,ac in by_tile[name]:
                masks[role][ar-r,ac-c]=True
                if role=="nonship" and adapt.inside(ar,ac):
                    masks["train_nonship"][ar-r,ac-c]=True
            ship,unc,explicit=(adapt.around(masks[k]) for k in ("ship","uncertain","nonship"))
            neg=adapt.around(masks["train_nonship"])<=10
            counts["retained_nonship_centers"]+=int(masks["train_nonship"].sum())
            supervised=domain&((unc>10)|masks["ship"])
            eligible=supervised&(ship>10)&(unc>10)
            for i in range(0,h,WIN):
                for j in range(0,w,WIN):
                    sl=np.s_[i:i+WIN,j:j+WIN]
                    m=supervised[sl]
                    if not m.any():
                        continue
                    pad=((0,WIN-m.shape[0]),(0,WIN-m.shape[1]))
                    assert np.array_equal(known[nwin],np.pad(m,pad))
                    use=np.pad((eligible&neg)[sl],pad)
                    safe=np.pad((eligible&(explicit>10))[sl],pad)
                    if use.any():
                        seed=int.from_bytes(hashlib.sha256(f"hard-background-v1|{name}|{i}|{j}".encode()).digest()[:8],"big")
                        hard[nwin],matched[nwin],n,bad=assign(use,safe,seed)
                        counts["initial_full_or_fragment_shapes"]+=n
                        counts["unplaceable_shapes_omitted_both_arms"]+=bad
                        counts["initial_hard_cells"]+=int(use.sum())
                        counts["proposed_windows"]+=1
                    center_counts[nwin]=int(np.count_nonzero(np.pad(masks["train_nonship"][sl],pad)&hard[nwin]))
                    nwin+=1
    assert nwin==len(known) and not np.any((hard|matched)&~known) and not np.any((hard|matched)&(targets==1))
    assert np.array_equal(hard.sum((1,2)),matched.sum((1,2))) and not (hard&matched).any()
    counts.update(dict(equal_weight_cells_each=int(hard.sum()),windows_with_both=int(hard.any((1,2)).sum()),training_windows=nwin,
                       nonship_centers_in_weighted_region=int(center_counts.sum())))
    per_seed={}
    pos=np.flatnonzero(((targets==1)&known).any((1,2)))
    weight_cells=hard.sum((1,2))
    loss_cells=known.sum((1,2))
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        ids=np.column_stack((rng.choice(len(known),(STEPS,2)),rng.choice(pos,(STEPS,2))))
        per_seed[str(seed)]=dict(weighted_cell_presentations=int(weight_cells[ids].sum()),
                                all_eligible_cell_presentations=int(loss_cells[ids].sum()),
                                sampled_windows_with_extra_weight=int((weight_cells[ids]>0).sum()),
                                distinct_weighted_nonship_centers_in_sampled_windows=int(center_counts[np.unique(ids)].sum()))
    np.savez_compressed(cache/"weights_masks.npz",hard=hard,matched=matched)
    put(HERE/"admission.json",dict(supervision=dict(counts),per_seed_exposure=per_seed,domain=get(PRIOR/"split.json"),loss_weight=5,
                                    identical_mask_area_by_training_patch=True))
    print(counts,flush=True)


def train(data):
    torch=adapt.gpu_setup()
    from dense import CenterModel
    import torch.nn.functional as F
    cache=data/HERE.name
    with np.load(data/PRIOR.name/"patches.npz") as z:
        x=torch.from_numpy(z["rd"][:,None]).cuda()
        known=torch.from_numpy(z["mask"][:,None]).cuda()
        targets=torch.from_numpy(z["target"][:,None]).cuda()
        pos=np.flatnonzero(((z["target"]==1)&z["mask"]).any((1,2)))
    with np.load(cache/"weights_masks.npz") as f:
        extras={k:torch.from_numpy(f[k][:,None]).cuda() for k in ("hard","matched")}
        marked=f["hard"].sum((1,2))
    logs={}
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        ids=np.column_stack((rng.choice(len(x),(STEPS,2)),rng.choice(pos,(STEPS,2))))
        batch_hash=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
        for init in START:
            for method in METHODS:
                torch.manual_seed(seed)
                model=CenterModel().cuda().train()
                if init=="position":
                    model.load_state_dict(torch.load(data/adapt.SOURCE.name/f"{init}_{seed}.pt",map_location="cpu"))
                opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
                losses=[]
                for ix in ids:
                    heat,mask=targets[ix],known[ix]
                    logit=model(x[ix])[:,:,CONTEXT:-CONTEXT,CONTEXT:-CONTEXT]
                    p=logit.sigmoid()
                    center=(heat==1)&mask
                    neg=F.softplus(logit)*p.square()*(1-heat)**4
                    pos_loss=F.softplus(-logit)*(1-p).square()*center
                    if method!="plain":
                        neg=neg*(1+4*extras[method][ix].to(neg.dtype))
                    loss=((neg*mask).sum()+pos_loss.sum())/center.sum().clamp_min(1)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    losses.append(float(loss.detach()))
                name=f"{init}_{method}_{seed}"
                torch.save(model.state_dict(),cache/(name+".pt"))
                rec=dict(first8=float(np.mean(losses[:8])),last8=float(np.mean(losses[-8:])),
                         extra_cell_exposures=int(marked[ids].sum()) if method!="plain" else 0,
                         unique_windows=len(np.unique(ids)),batch_sequence_sha256=batch_hash)
                if method=="plain":
                    prior=torch.load(data/PRIOR.name/f"{init}_rd_{seed}.pt",map_location="cpu")
                    rec["maximum_parameter_difference_from_previous"]=max(float((v.cpu()-prior[k]).abs().max()) for k,v in model.state_dict().items())
                    assert rec["maximum_parameter_difference_from_previous"]==0
                logs[name]=rec
                print(name,rec,flush=True)
    put(HERE/"training.json",dict(seeds=SEEDS,steps=STEPS,hardware=torch.cuda.get_device_name(),parameters=sum(p.numel() for p in model.parameters()),fits=logs))


def predict(data,day,per_seed=False):
    torch=adapt.gpu_setup()
    from dense import CenterModel,peak_indices,suppress
    cache=data/HERE.name
    folder=data/adapt.SOURCE.name/day
    nets={}
    for init in START:
        for method in METHODS:
            name=f"{init}_{method}"
            nets[name]=[]
            for seed in SEEDS:
                m=CenterModel().cuda().eval()
                m.load_state_dict(torch.load(cache/f"{name}_{seed}.pt",map_location="cpu"))
                nets[name].append(m)
    shards=defaultdict(list)
    tiles=cells=0
    for file in get(folder/"grid.json")["files"]:
        with np.load(folder/file) as z,torch.inference_mode():
            r0,c0=z["offset"]
            sr,sc,h,w=z["core"]
            r,c=r0+sr,c0+sc
            if day==DAY and adapt.split(r,c)!="cal":
                continue
            domain=z["domain"]
            mask=np.zeros_like(domain)
            rr,cc=np.ogrid[r:r+h,c:c+w]
            mask[sr:sr+h,sc:sc+w]=domain[sr:sr+h,sc:sc+w]&(adapt.inside(rr,cc) if day==DAY else True)
            x=torch.from_numpy(z["rd"][None,None]).cuda()
            tiles+=1
            cells+=int(mask.sum())
            for arm,models in nets.items():
                maps=torch.stack([m(x) for m in models])
                fields=({f"{arm}_{s}":m for s,m in zip(SEEDS,maps)} if per_seed else {arm:maps.mean(0)})
                for key,out in fields.items():
                    field=out[0,0].cpu().numpy()
                    ys,xs=peak_indices(field,domain)
                    take=mask[ys,xs]
                    ys,xs=ys[take],xs[take]
                    shards[key].append(np.column_stack((field[ys,xs],r0+ys,c0+xs)))
    predictions={}
    with np.load(data/PRIOR.name/(day+".npz")) as old:
        for arm,rows in shards.items():
            flat=np.concatenate(rows)
            calls=[("sea",float(s),0,0,int(r),int(c),c*20.,r*20.) for s,r,c in flat]
            pred=np.asarray([(v[1],v[4],v[5]) for v in suppress(calls)],dtype="f8").reshape(-1,3)
            if arm.endswith("_plain"):
                assert np.array_equal(pred,old[arm.split("_")[0]+"_rd__rd"])
            predictions[arm]=pred
    np.savez_compressed(cache/(day+("_seeds" if per_seed else "")+".npz"),**predictions)
    expected=get(PRIOR/f"scan_{day}.json")
    assert cells==expected["cells"] and tiles==expected["tiles"]
    if not per_seed:
        put(HERE/f"scan_{day}.json",dict(tiles=tiles,cells=cells,area_km2=cells*.0004,candidates={k:len(v) for k,v in predictions.items()},
                                         both_plain_baseline_retained_scores_and_centers_exact=True))
    print(day,{k:len(v) for k,v in predictions.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","train","predict"));p.add_argument("data",type=Path)
    p.add_argument("--day",default=DAY,choices=(DAY,LATE));p.add_argument("--per-seed",action="store_true");a=p.parse_args()
    (a.data/HERE.name).mkdir(exist_ok=True,parents=True)
    if a.stage=="prepare":prepare(a.data)
    elif a.stage=="train":train(a.data)
    else:predict(a.data,a.day,a.per_seed)
