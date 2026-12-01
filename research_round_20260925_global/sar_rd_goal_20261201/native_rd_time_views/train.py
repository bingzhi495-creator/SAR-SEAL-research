"""Matched 4-channel supervision with three segment representations and two initialization sources."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from time_inputs import HERE,read,put

sys.path.insert(0,str(HERE.parent/"native_rd_stratified_training"))
from train_pairs import stratified
from fit import Net,SEEDS,DAYS,batches,partitions,metrics,threshold

ARMS=("ordered","permuted","mean_repeated")


def make(seed,source,root):
    torch.manual_seed(seed)
    model=Net()
    model.layers[0]=nn.Conv2d(4,8,3,padding=1)
    err=None
    if source=="focused":
        teacher=Net()
        path=root/"native_rd_bag_sar_transfer"/"derived"/f"single_{seed}.pt"
        weights=torch.load(path,map_location="cpu",weights_only=True)
        teacher.load_state_dict(weights)
        state=dict(weights)
        state["layers.0.weight"]=weights["layers.0.weight"].repeat(1,4,1,1)*.25
        model.load_state_dict(state)
        with torch.inference_mode():
            sample=torch.linspace(-1,1,64*64).reshape(1,1,64,64)
            err=float((teacher(sample)-model(sample.repeat(1,4,1,1))).abs().max())
            assert err<5.e-6
    return model,err


def digest(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def predict(model,inputs):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(x).sigmoid() for x in inputs.split(64)]).numpy()


def run(data):
    cache=data/HERE.name
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as f:z={k:f[k] for k in f.files}
    train,cal,late,far=partitions(z)
    assert np.array_equal(far,np.load(data/"native_rd_crop_classification/derived/far.npy"))
    y=z["y"]
    with np.load(cache/"views.npz") as v:
        assert np.array_equal(z["key"],v["key"])
        a=v["ordered"]; perm=v["permutation"]; mean=v["mean"]
    pp=a[np.arange(len(a))[:,None],perm]
    assert np.array_equal(np.sort(a,axis=1),np.sort(pp,axis=1))
    xx=dict(ordered=torch.from_numpy(a),permuted=torch.from_numpy(pp),
            mean_repeated=torch.from_numpy(np.repeat(mean[:,None],4,axis=1)))
    assert all(tuple(x.shape)==(531,4,64,64) and torch.isfinite(x).all() for x in xx.values())
    scores={};audit={}
    pos=torch.tensor(float((y[train]==0).sum()/y[train].sum()))
    target=torch.from_numpy(y.astype("f4"))
    for seed in SEEDS:
        plan=batches(train,seed)
        assert np.all(train[plan])
        for source in ("random","focused"):
            signatures=[]
            for arm in ARMS:
                net,err=make(seed,source,data)
                sig=digest(net);signatures.append(sig)
                x=xx[arm];key=f"{source}_{arm}_{seed}"
                if source=="focused":scores["zero_"+arm+"_"+str(seed)]=predict(net,x)
                net.train()
                opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
                for ix in plan:
                    loss=F.binary_cross_entropy_with_logits(net(x[ix]),target[ix],pos_weight=pos)
                    opt.zero_grad();loss.backward();opt.step()
                scores[key]=predict(net,x)
                audit[key]=dict(initial_state=sig,batch_schedule=hashlib.sha256(plan.astype("<i8").tobytes()).hexdigest(),
                    distinct_train_images=len(np.unique(plan)),steps=len(plan),slots=plan.size,
                    positive_slots=int(y[plan].sum()),negative_slots=int((y[plan]==0).sum()),
                    parameters=sum(p.numel() for p in net.parameters()),teacher_input_replication_check_err=err)
                print(key,flush=True)
            assert len(set(signatures))==1
    source_cut=read(HERE.parent/"native_rd_bag_sar_transfer/thresholds.json")["cuts"]
    reports={};cuts={}
    groups=dict(later=late,later_far=far,**{d:z["day"]==d for d in DAYS[7:]},**{d+"_far":far&(z["day"]==d) for d in DAYS[7:]})
    for source in ("random","focused","zero"):
        for arm in ARMS:
            key=f"{source}_{arm}"
            seed_names=[f"{key}_{s}" for s in SEEDS]
            scores[key]=np.mean([scores[k].astype("f8") for k in seed_names],axis=0)
            for k in [key]+seed_names:
                if source=="zero":cut=source_cut["single" if k==key else "single_"+k.split("_")[-1]]
                else:cut=threshold(y[cal],scores[k][cal])
                cuts[k]=cut
                reports[k]={g:dict(metrics=metrics(y[m],scores[k][m],cut),stratified=stratified(z,scores[k],m)) for g,m in groups.items()}
    np.savez_compressed(cache/"scores.npz",**scores)
    put(HERE/"training.json",dict(three_initializations_per_source=True,routes=audit,parameter_updates=18*120))
    put(HERE/"thresholds.json",cuts);put(HERE/"results.json",reports)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    run(p.parse_args().data)

