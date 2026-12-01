"""Short-budget distilled RD detection using only teacher maps and acquisition headers."""
from copy import deepcopy
import argparse
import json
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from prepare import ROOT,LOCAL,OUT,TRAIN,TEST,paths,read,save
sys.path.insert(0,str(ROOT/"heatmap_transfer"))
from train import Heatmap, normalize
from scan import centers


def source_model():
    model=Heatmap()
    model.load_state_dict(torch.load(ROOT/"heatmap_transfer/private/focused.pt",map_location="cpu",weights_only=True))
    return model.cuda().eval()


def score(model,batch):
    values=model(batch).sigmoid()
    return values[:,0]*(1-values[:,1])


def schedule(n):
    rng=random.Random(43)
    indices=list(range(n))
    def samples():
        while True:
            rng.shuffle(indices)
            yield from indices
    gen=samples()
    return [[(next(gen),rng.random()<.5) for _ in range(2)] for _ in range(384)]


def loss_map(pred,target,base,valid):
    joint=.75*target+.25*base
    ce=F.binary_cross_entropy(pred.clamp(1e-6,1-1e-6),joint,reduction="none")
    ce=ce.flatten(1)
    target=target.flatten(1)
    valid=valid.flatten(1)
    denom=valid.sum(1)
    if (denom==0).any():
        raise ValueError("A chart has no shared physical support")
    dense=(ce*valid).sum(1)/denom
    ranking=target.masked_fill(~valid,-1)
    highest,idx=ranking.topk(328,dim=1)
    active=highest>0
    hot=(ce.gather(1,idx)*active).sum(1)/active.sum(1).clamp_min(1)
    return torch.where(active.any(1),.25*dense+.75*hot,dense).mean()


def fit():
    torch.manual_seed(43)
    torch.cuda.manual_seed_all(43)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    reg=read(LOCAL/"mapping.json")
    keys,perm=reg["keys"],reg["permutation"]
    _,_,rd_dir=paths(TRAIN)
    src=source_model()
    imgs=torch.from_numpy(np.stack([normalize(rd_dir/(k+".npy")) for k in keys])[:,None])
    teachers=[]
    valid=[]
    for key in keys:
        with np.load(LOCAL/"soft"/(key+".npz"),allow_pickle=False) as f:
            teachers.append(f["soft"])
            valid.append(f["valid"])
    teachers=torch.from_numpy(np.stack(teachers))
    valid=torch.from_numpy(np.stack(valid))
    valid=valid&valid[perm]
    assert valid.flatten(1).any(1).all()
    with torch.inference_mode():
        anchor=torch.cat([score(src,imgs[i:i+4].cuda()).cpu() for i in range(0,len(keys),4)])
    samples=schedule(len(keys))
    stats=dict(train_day=TRAIN,seed=43,charts=len(keys),seen_charts=len({i for batch in samples for i,_ in batch}),
               steps_each=384,batch=2,shared_training_cells_minimum=int(valid.flatten(1).sum(1).min()),
               shared_training_cells_sum=int(valid.sum()),no_artificial_rd_labels=True,
               external_teacher="same-day dual-polarization xView3 on focused GRD; joint heatmap",
               inference_input="measured single VH RD power projection only",runs={})
    for name,assignment in (("aligned",list(range(len(keys)))),("disjoint",perm)):
        start=time.monotonic()
        model=deepcopy(src).train()
        model.encoder.eval()
        trainable=[v for v in model.parameters() if v.requires_grad]
        opt=torch.optim.AdamW(trainable,lr=.0003,weight_decay=.0001)
        losses=[]
        for step,batch in enumerate(samples):
            used=[]
            for i,flipped in batch:
                values=imgs[i],teachers[assignment[i]].float(),anchor[i],valid[i]
                used.append([x.flip([-1]) if flipped else x for x in values])
            x,y,base,v=[torch.stack(z).cuda() for z in zip(*used)]
            for group in opt.param_groups:
                group["lr"]=(.0003 if step<288 else .000075)*min(1.,(step+1)/24)
            opt.zero_grad(set_to_none=True)
            loss=loss_map(score(model,x),y,base,v)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite distillation objective")
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        torch.save({k:v.cpu() for k,v in model.state_dict().items()},LOCAL/(name+".pt"))
        stats["runs"][name]=dict(steps=len(losses),time_s=time.monotonic()-start,trainable=sum(v.numel() for v in trainable),
                                 per_64_step_mean=[float(np.mean(losses[i:i+64])) for i in range(0,384,64)])
        save(OUT/"training.json",stats)
        print(name,stats["runs"][name]["per_64_step_mean"],flush=True)


@torch.inference_mode()
def infer(day):
    fp,_,rd_dir=paths(day)
    torch.set_num_threads(2)
    keys=sorted(read(fp/"selection.json")["chart_ids"],key=int)
    models={}
    result={}
    for name in ("aligned","disjoint"):
        model=Heatmap().cuda().eval()
        model.load_state_dict(torch.load(LOCAL/(name+".pt"),map_location="cpu",weights_only=True))
        models[name]=model
        result[name]={}
    for i in range(0,len(keys),6):
        batch=keys[i:i+6]
        x=torch.from_numpy(np.stack([normalize(rd_dir/(k+".npy")) for k in batch])[:,None]).cuda()
        for name,model in models.items():
            for k,values in zip(batch,score(model,x).cpu().numpy()):
                result[name][k]=centers(values)
    folder=LOCAL/day
    folder.mkdir(exist_ok=True)
    for name,rows in result.items():
        assert set(rows)==set(keys)
        (folder/(name+".json")).write_text(json.dumps(rows,allow_nan=False,separators=(",",":")),encoding="utf8")
    save(OUT/("scan_"+day+".json"),{name:dict(charts=len(rows),total_calls=sum(len(v["scores"]) for v in rows.values()))
                                    for name,rows in result.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=("fit","infer"))
    parser.add_argument("day",nargs="?",choices=(TRAIN,TEST))
    args=parser.parse_args()
    if args.task=="fit":
        fit()
    else:
        infer(args.day)
