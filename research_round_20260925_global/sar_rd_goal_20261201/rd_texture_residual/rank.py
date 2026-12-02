"""Train equal-budget residual heads on ordinary measured dual-polarization patches."""

import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rd_local_scale_rank"))
from scale_rank import original, prior, SCORE

ARMS = ("score_only", "marginal", "paired", "rotated")
SEEDS = (71,137,223)
SIDE = 5
COORDINATES = np.arange(-2,3)


def extract(data,day,folder=HERE,include_mask=False):
    scopes=("train","full") if day in prior.EARLY else ("full","sub")
    calls={scope:original(day,data,scope) for scope in scopes}
    all_coords=np.vstack([call[:,1:] for call in calls.values()]).astype(int)
    points,row_id=np.unique(all_coords,axis=0,return_inverse=True)
    owners=defaultdict(list)
    for i,(r,c) in enumerate(points):
        owners[prior.audit.adapt.tile_name(r,c)].append(i)
    patches=np.zeros((len(points),2,SIDE,SIDE),"f4")
    complete=np.zeros(len(points),bool)
    measured=np.zeros((len(points),SIDE,SIDE),bool) if include_mask else None
    inspections=0
    for name,ix in owners.items():
        with np.load(data/"dense_polar_channels"/day/name,allow_pickle=False) as f:
            xy=points[ix]-f["offset"]
            support=f["domain"]
            bands=np.stack([f["vh"],f["vv"]])
        r,c=xy.T
        assert support[r,c].all()
        rr=r[:,None,None]+COORDINATES[None,:,None]
        cc=c[:,None,None]+COORDINATES[None,None,:]
        sy,sx=support.shape
        valid=(rr>=0)&(rr<sy)&(cc>=0)&(cc<sx)
        rr,cc=rr.clip(0,sy-1),cc.clip(0,sx-1)
        observed=valid & support[rr,cc]
        inside=observed.all((1,2))
        indices=np.asarray(ix)[inside]
        complete[indices]=True
        if include_mask:
            patches[ix]=np.where(observed[:,None],bands[:,rr,cc].transpose(1,0,2,3),0.)
            measured[ix]=observed
        else:
            patches[indices]=bands[:,rr[inside],cc[inside]].transpose(1,0,2,3)
        for i in np.flatnonzero(inside)[:max(0,16-inspections)]:
            np.testing.assert_array_equal(patches[ix[i]], bands[:,r[i]-2:r[i]+3,c[i]-2:c[i]+3])
            inspections+=1
    assert inspections==16 and np.isfinite(patches).all()
    record={}
    saved={}
    start=0
    for scope,stream in calls.items():
        idx=row_id[start:start+len(stream)]
        np.testing.assert_array_equal(points[idx],stream[:,1:])
        saved[f"{scope}_calls"]=stream
        saved[f"{scope}_patches"]=patches[idx]
        saved[f"{scope}_valid"]=complete[idx]
        record[scope]=dict(all=len(stream),with_100m_dual_support=int(complete[idx].sum()))
        if include_mask:
            saved[f"{scope}_mask"]=measured[idx]
            recorded=measured[idx].sum((1,2))
            record[scope]["smallest_effective_cells"]=int(recorded.min())
            record[scope]["median_effective_cells"]=float(np.median(recorded))
        start+=len(stream)
    np.savez_compressed(data/folder.name/f"{day}_patches.npz",**saved)
    prior.put(f"support_{day}.json",dict(scopes=record,exact_independent_slices_checked=inspections))


def training_examples(data,folder=HERE,include_mask=False):
    items=[]
    proportions={}
    for day in prior.EARLY:
        anchor,labels,outside,_=prior.samples(day,data)
        with np.load(data/"peak_aligned_identity"/f"{day}_blind.npz") as a, \
                np.load(data/folder.name/f"{day}_patches.npz") as f:
            np.testing.assert_array_equal(a["calls"],f["train_calls"])
            bank=a["features"][:,:24].astype("f8")
            lookup={v.tobytes():i for i,v in enumerate(bank)}
            assert len(lookup)==len(bank)
            ix=np.array([lookup[v.tobytes()] for v in np.vstack([anchor,outside["random"]])])
            assert len(np.unique(ix))==len(ix)
            roles=np.r_[labels.astype(int),np.full(len(outside["random"]),2)]
            observed=f["train_mask"][ix] if include_mask else None
            keep=observed[:,2,2] if include_mask else f["train_valid"][ix]
            ix=ix[keep]
            proportions[day]=dict(total=Counter(roles.tolist()),supported=Counter(roles[keep].tolist()))
            rows=(f["train_calls"][ix,0],f["train_patches"][ix],roles[keep])
            items.append((*rows,observed[keep]) if include_mask else rows)
    return [np.concatenate(a) for a in zip(*items)],proportions


def targets(labels):
    weights=np.zeros(len(labels),"f4")
    for label,w in ((0,.4),(1,.4),(2,.2)):
        group=labels==label
        assert group.any()
        weights[group]=w/group.sum()
    return torch.tensor(labels==1,dtype=torch.float32),torch.from_numpy(weights)


def prepare(data):
    (x,raw,labels),proportions=training_examples(data)
    return x,raw,*targets(labels),proportions


def design(score,patch,arm):
    if arm=="score_only":
        values=np.zeros((len(score),2,SIDE**2),"f4")
    elif arm=="marginal":
        values=np.sort(patch.reshape(-1,2,SIDE**2),axis=2)
    elif arm=="rotated":
        values=patch.copy()
        values[:,1]=np.rot90(patch[:,1],k=1,axes=(1,2))
        np.testing.assert_array_equal(np.sort(values.reshape(-1,2,SIDE**2),axis=2),
                                      np.sort(patch.reshape(-1,2,SIDE**2),axis=2))
        values=values.reshape(-1,2,SIDE**2)
    else:
        assert arm=="paired"
        values=patch.reshape(-1,2,SIDE**2)
    return np.column_stack([score,values.reshape(len(score),2*SIDE**2)]).astype("f4")


def standardize(x,mean,sigma):
    return ((x-mean)/sigma).clip(-5,5)


def train_head(x,original_score,target,weight,seed):
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(x.shape[1],16),nn.Tanh(),nn.Linear(16,1))
    nn.init.zeros_(net[2].weight)
    nn.init.zeros_(net[2].bias)
    opt=torch.optim.AdamW(net.parameters(),lr=.010,weight_decay=.03)
    scores=torch.as_tensor(original_score,dtype=torch.float32)
    features=torch.from_numpy(x)
    trail=[]
    for _ in range(160):
        opt.zero_grad()
        delta=net(features).squeeze(1)
        loss=(F.binary_cross_entropy_with_logits(scores+delta,target,reduction="none")*weight).sum()
        loss=loss + .025*(weight*delta.square()).sum()
        loss.backward()
        opt.step()
        trail.append(float(loss.detach()))
    assert trail[-1]<trail[0]
    checkpoint={f"layer{i}_{key}":value.detach().numpy() for i,m in enumerate((net[0],net[2]))
                for key,value in m.named_parameters()}
    return checkpoint,dict(initial=trail[0],last_update_loss=trail[-1],
                           parameters=sum(v.numel() for v in net.parameters()))


def train(data):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    base,patch,targets,weights,splits=prepare(data)
    model={}
    summary={}
    for arm in ARMS:
        raw=design(base,patch,arm)
        center=raw.mean(axis=0)
        scale=np.maximum(raw.std(axis=0),.1)
        model[arm+"_center"],model[arm+"_scale"]=center,scale
        x=standardize(raw,center,scale)
        summary[arm]={}
        for seed in SEEDS:
            arrays,report=train_head(x,base,targets,weights,seed)
            model.update({f"{arm}_{seed}_{k}":v for k,v in arrays.items()})
            summary[arm][str(seed)]=report
    np.savez(data/HERE.name/"weights.npz",**model)
    prior.put("training.json",dict(by_day=splits,trained_candidates=len(base),seeds=SEEDS,
        architectures=summary,updates=160,weight_decay=.03,residual_penalty=.025,batch="entire"))


def predict(x,weights,arm,seed):
    prefix=f"{arm}_{seed}_"
    w,b=[weights[prefix+"layer0_"+k] for k in ("weight","bias")]
    v,c=[weights[prefix+"layer1_"+k] for k in ("weight","bias")]
    result=(np.tanh(x@w.T+b)@v.T+c)[:,0]
    # Perform a second forward implementation on a fixed subset.
    with torch.inference_mode():
        chosen=torch.from_numpy(x[:16])
        hidden=torch.tanh(F.linear(chosen,torch.from_numpy(w),torch.from_numpy(b)))
        alt=F.linear(hidden,torch.from_numpy(v),torch.from_numpy(c))[:,0].numpy()
        # Two float32 BLAS implementations can use different reduction orders.
        np.testing.assert_allclose(result[:16],alt,atol=1e-5,rtol=0)
    return result


def apply(data,day):
    cache=data/HERE.name
    meta=prior.get(HERE.parent/"candidate_background_control"/f"scan_{day}.json")
    diag={}
    with np.load(cache/f"{day}_patches.npz") as values, np.load(cache/"weights.npz") as weights:
        for scope in (("full",) if day in prior.EARLY else ("full","sub")):
            call=values[f"{scope}_calls"]
            keep=values[f"{scope}_valid"]
            patch=values[f"{scope}_patches"][keep]
            outputs={"ordinary":call}
            diag[scope]={}
            for arm in ARMS:
                x=design(call[keep,0],patch,arm)
                x=standardize(x, weights[arm+"_center"],weights[arm+"_scale"])
                adjust=np.mean([predict(x,weights,arm,seed) for seed in SEEDS],axis=0)
                ranking=call[:,0].copy()
                ranking[keep]+=adjust
                order=np.argsort(-ranking,kind="stable")
                outputs[arm]=np.column_stack([ranking[order],call[order,1:]])
                np.testing.assert_array_equal(outputs[arm][np.argsort(order),1:],call[:,1:])
                np.testing.assert_array_equal(ranking[~keep],call[~keep,0])
                diag[scope][arm]=dict(abs_correction_50_90_max=np.quantile(np.abs(adjust),[.5,.9,1.]).tolist())
            suffix="_sub" if scope=="sub" else ""
            np.savez_compressed(cache/f"{day}{suffix}_calls.npz",**outputs)
    prior.put(f"scan_{day}.json",dict(meta,score_check=diag))


def run(stage,data):
    (data/HERE.name).mkdir(exist_ok=True)
    prior.HERE=SCORE.HERE=HERE
    if stage=="calibrate":
        for day in prior.EARLY:
            extract(data,day)
        train(data)
        for day in prior.EARLY:
            apply(data,day)
        SCORE.calibrate(data)
    else:
        lock=HERE/"thresholds.json"
        digest=hashlib.sha256(lock.read_bytes()).digest()
        assert prior.get(lock)["ships"]==88
        for day in prior.LATER:
            extract(data,day)
            apply(data,day)
        SCORE.evaluate(data)
        assert hashlib.sha256(lock.read_bytes()).digest()==digest


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("calibrate","evaluate"))
    parser.add_argument("data",type=Path)
    args=parser.parse_args()
    run(args.stage,args.data)
