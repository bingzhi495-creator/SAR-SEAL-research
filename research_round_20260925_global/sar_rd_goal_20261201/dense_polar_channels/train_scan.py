"""Fit equal-capacity two-input dense heatmaps on paired July RD and scan full later scenes."""
import argparse
import os
from collections import Counter,defaultdict
import hashlib
from pathlib import Path
import sys

import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT", HERE.parent)).resolve()
sys.path.insert(0,str(ROOT/"multidate_dense_control"))
from experiment import EARLY,LATER,get,put,scan,adapt,split
from dense import CenterModel,peak_indices,suppress

ARMS={"vh_copy":("vh","vh"),"vv_copy":("vv","vv"),"aligned":("vh","vv"),
      "wrong":("vh","shuffle"),"log_difference":("vh","ratio"),"wrong_far":("vh","far")}
SEEDS=adapt.SEEDS
C=adapt.CONTEXT
WIN=adapt.WIN


def retained(entries,src):
    names=set(get(src/"grid.json")["files"])
    kept=[]
    maps={}
    for rec in entries:
        _,_,r,c=rec
        name=adapt.tile_name(r,c)
        if name not in names:continue
        if name not in maps:
            with np.load(src/name) as z:
                maps[name]=(z["offset"],z["domain"])
        (r0,c0),valid=maps[name]
        if valid[r-r0,c-c0]:kept.append(rec)
    return kept


def prepare(data):
    scan.geolibs()
    out=data/HERE.name
    summary={}
    for day in EARLY:
        src=out/day
        _,entries,_,_=adapt.read_truth(day,data)
        selected=retained(entries,src)
        roles=defaultdict(Counter)
        by_tile=defaultdict(list)
        for role,_,r,c in selected:
            group=split(day,r,c) if adapt.inside(r,c) else "guard"
            roles[group][role]+=1
        # Keep all previously supported annotations for local protection at input-domain boundaries.
        for role,_,r,c in entries:by_tile[adapt.tile_name(r,c)].append((role,r,c))
        fields=defaultdict(list)
        counts=Counter()
        for name in get(src/"grid.json")["files"]:
            with np.load(src/name) as z:
                r0,c0=z["offset"];sr,sc,h,w=z["core"];r,c=r0+sr,c0+sc
                group=split(day,r,c)
                rr,cc=np.ogrid[r:r+h,c:c+w]
                valid=z["domain"][sr:sr+h,sc:sc+w]&adapt.inside(rr,cc)
                counts[group]+=int(valid.sum())
                if group!="train" or not valid.any():continue
                ship=np.zeros((h,w),bool);unknown=np.zeros_like(ship)
                for role,ar,ac in by_tile[name]:
                    if role=="ship":ship[ar-r,ac-c]=True
                    elif role=="uncertain":unknown[ar-r,ac-c]=True
                known=valid&((adapt.around(unknown)>10)|ship)
                heat=np.exp(-adapt.around(ship)**2/(2*1.5**2)).astype("f4")
                channels={key:np.pad(z[key],C) for key in ("vh","vv","ratio")}
                channels["shuffle"]=np.pad(np.load(src/(name[:-4]+"_shuffle.npy")),C)
                channels["far"]=np.pad(np.load(src/(name[:-4]+"_far.npy")),C)
                for i in range(0,h,WIN):
                    for j in range(0,w,WIN):
                        ih,jw=min(WIN,h-i),min(WIN,w-j)
                        sl=np.s_[i:i+ih,j:j+jw]
                        if not known[sl].any():continue
                        pad=((0,WIN-ih),(0,WIN-jw))
                        fields["mask"].append(np.pad(known[sl],pad))
                        fields["target"].append(np.pad(heat[sl],pad))
                        for key,field in channels.items():
                            a=field[sr+i:sr+i+ih+2*C,sc+j:sc+j+jw+2*C]
                            fields[key].append(np.pad(a,((0,WIN+2*C-a.shape[0]),(0,WIN+2*C-a.shape[1]))))
        x={k:np.stack(a) for k,a in fields.items()}
        center=(x["target"]==1)&x["mask"]
        assert center.sum()==roles["train"]["ship"]
        np.savez(out/(day+"_patches.npz"),**x)
        previous=data/("ossdd_dense_adaptation/patches.npz" if day==EARLY[0] else "multidate_dense_control/second_patches.npz")
        with np.load(previous) as f:
            identical=all(np.array_equal(x[k],f[t]) for k,t in (("target","target"),("vh","rd"),("mask","mask")))
        summary[day]=dict(roles=roles,train_cells=counts["train"],cal_cells=counts["cal"],windows=len(center),
                          positive_windows=int(center.any((1,2)).sum()),legacy_vh_window_and_label_tables_exact=identical)
    put(HERE/"admission.json",summary)


def model(data,seed,torch):
    from torch import nn
    old=CenterModel()
    old.load_state_dict(torch.load(data/"ossdd_dense_detector"/f"position_{seed}.pt",map_location="cpu"))
    new=CenterModel()
    new.load_state_dict(old.state_dict())
    first=old.net[0]
    two=nn.Conv2d(2,first.out_channels,first.kernel_size,padding=first.padding,dilation=first.dilation)
    with torch.no_grad():
        two.weight.copy_(first.weight.repeat(1,2,1,1)*.5);two.bias.copy_(first.bias)
    new.net[0]=two
    return old,new


def train(data,far_only=False):
    import torch.nn.functional as F
    torch=adapt.gpu_setup()
    out=data/HERE.name
    tables=[]
    for day in EARLY:
        with np.load(out/(day+"_patches.npz")) as f:tables.append({k:f[k] for k in f.files})
    centers=[((q["target"]==1)&q["mask"]).sum((1,2)) for q in tables]
    labels=np.concatenate(centers)
    arrays={k:torch.from_numpy(np.concatenate([q[k] for q in tables])[:,None]).cuda() for k in tables[0]}
    del tables
    records={}
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        one=np.column_stack((rng.choice(len(centers[0]),(96,2)),rng.choice(np.flatnonzero(centers[0]),(96,2))))
        selected=one.copy()
        rng=np.random.default_rng(np.random.SeedSequence([seed,20200724,1]))
        substituted=0
        for step in range(96):
            for slot in (1,3):
                target=centers[0][one[step,slot]]
                mask=centers[1]>0 if slot==3 else np.ones(len(centers[1]),bool)
                delta=np.abs(centers[1]-target)
                options=np.flatnonzero(mask&(delta==delta[mask].min()))
                replacement=rng.choice(options)
                substituted+=int(centers[1][replacement]!=target)
                selected[step,slot]=len(centers[0])+replacement
        for arm,(left,right) in ARMS.items():
            if (arm=="wrong_far")!=far_only:continue
            torch.manual_seed(seed)
            old,net=model(data,seed,torch)
            old=old.cuda().eval();net=net.cuda().train()
            probe=arrays["vh"][selected[0]]
            with torch.no_grad():
                err=float((old(probe)-net(torch.cat((probe,probe),1))).abs().max())
            assert err<3e-5
            opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
            losses=[]
            for ix in selected:
                x=torch.cat([arrays[k][ix] for k in (left,right)],dim=1)
                heat,mask=arrays["target"][ix],arrays["mask"][ix]
                logits=net(x)[:,:,C:-C,C:-C]
                p=logits.sigmoid();positive=(heat==1)&mask
                negative=F.softplus(logits)*p.square()*(1-heat)**4
                pos=F.softplus(-logits)*(1-p).square()*positive
                loss=((negative*mask).sum()+pos.sum())/positive.sum().clamp_min(1)
                opt.zero_grad();loss.backward();opt.step()
                losses.append(float(loss.detach()))
            name=f"{arm}_{seed}"
            torch.save(net.state_dict(),out/(name+".pt"))
            records[name]=dict(initial_duplicate_input_max_logit_error=err,first8=float(np.mean(losses[:8])),
                last8=float(np.mean(losses[-8:])),center_exposures=int(labels[selected].sum()),
                sample_schedule_sha256=hashlib.sha256(selected.astype("<i8").tobytes()).hexdigest(),
                slot_count_substitutions=substituted)
    put(HERE/("training_far.json" if far_only else "training.json"),dict(steps=96,source="OSSDD_true_center",seeds=SEEDS,batch_size=4,parameters=sum(p.numel() for p in net.parameters()),
                                  fits=records,hardware=torch.cuda.get_device_name()))


def predict(data,day,per_seed=False):
    torch=adapt.gpu_setup()
    out=data/HERE.name;src=out/day
    nets={}
    for arm in ARMS:
        nets[arm]=[]
        for seed in SEEDS:
            _,m=model(data,seed,torch);m.load_state_dict(torch.load(out/f"{arm}_{seed}.pt",map_location="cpu"))
            nets[arm].append(m.cuda().eval())
    rows=defaultdict(list);cells=0
    for name in get(src/"grid.json")["files"]:
        with np.load(src/name) as z,torch.inference_mode():
            r0,c0=z["offset"];sr,sc,h,w=z["core"];r,c=r0+sr,c0+sc
            if day in EARLY and split(day,r,c)!="cal":continue
            domain=z["domain"];mask=np.zeros_like(domain)
            qr,qc=np.ogrid[r:r+h,c:c+w]
            mask[sr:sr+h,sc:sc+w]=domain[sr:sr+h,sc:sc+w]&(adapt.inside(qr,qc) if day in EARLY else True)
            cells+=int(mask.sum())
            arrays={k:torch.from_numpy(z[k][None,None]).cuda() for k in ("vh","vv","ratio")}
            arrays["shuffle"]=torch.from_numpy(np.load(src/(name[:-4]+"_shuffle.npy"))[None,None]).cuda()
            arrays["far"]=torch.from_numpy(np.load(src/(name[:-4]+"_far.npy"))[None,None]).cuda()
            for arm,(left,right) in ARMS.items():
                x=torch.cat((arrays[left],arrays[right]),dim=1)
                fields=torch.stack([m(x) for m in nets[arm]])
                outputs=({f"{arm}_{s}":f for s,f in zip(SEEDS,fields)} if per_seed else {arm:fields.mean(0)})
                for name_,f in outputs.items():
                    field=f[0,0].cpu().numpy()
                    a,b=peak_indices(field,domain);ok=mask[a,b];a,b=a[ok],b[ok]
                    rows[name_].append(np.column_stack((field[a,b],r0+a,c0+b)))
    preds={}
    for arm,v in rows.items():
        inp=[("sea",float(s),0,0,int(a),int(b),b*20.,a*20.) for s,a,b in np.concatenate(v)]
        preds[arm]=np.array([(p[1],p[4],p[5]) for p in suppress(inp)]).reshape(-1,3)
    expected=get(HERE/"admission.json")[day]["cal_cells"] if day in EARLY else get(src/"grid.json")["joint_core_cells"]
    assert cells==expected
    np.savez_compressed(out/(day+("_seeds" if per_seed else "")+"_calls.npz"),**preds)
    if not per_seed:put(HERE/f"scan_{day}.json",dict(cells=cells,area_km2=cells*.0004,calls={k:len(v) for k,v in preds.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("prepare","train","predict"))
    p.add_argument("data",type=Path);p.add_argument("--day",choices=(*EARLY,*LATER),default=EARLY[0]);p.add_argument("--far-only",action="store_true");p.add_argument("--per-seed",action="store_true")
    a=p.parse_args()
    if a.stage=="prepare":prepare(a.data)
    elif a.stage=="train":train(a.data,a.far_only)
    else:predict(a.data,a.day,a.per_seed)
