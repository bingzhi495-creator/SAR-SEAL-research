"""Matched source-only CNN updates for real, weak-background, and repeated-identified-negative slots."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import hashlib
import json
import numpy as np
import sys
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"native_rd_bag_sar_transfer"))
from train_source import plan,Net,SEEDS,DAYS
ARMS=("original","empty","repeated_nonship")


def save(path,v):
    path.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n",encoding="utf8")


def source_data(data):
    with np.load(data/"native_rd_bag_sar_transfer/derived/source.npz") as z:
        x=np.concatenate((z["x"],z["extra_x"]))
        y=np.r_[z["y"],z["extra_y"]];d=np.r_[z["day"],z["extra_day"]];sw=np.r_[z["swath"],z["extra_swath"]]
        keys=np.r_[z["key"],z["extra_key"]]
        plans={s:plan(z["day"],z["y"],z["extra_day"],z["extra_y"],s)["expanded"] for s in SEEDS}
        train=np.isin(z["day"],DAYS[:5]);prior=float((z["y"][train]==0).sum()/z["y"][train].sum())
    assert (y[np.isin(d,DAYS[:5])].size, sum(y[np.isin(d,DAYS[:5])]))==(471,359)
    return x,y,d,sw,keys,plans,prior


def empty_views(data):
    path=data/HERE.name/"empty_focused.npz"
    with np.load(path,allow_pickle=False) as z:
        x,d,k,sw,split=(z[key] for key in ("x","day","key","swath","split"))
    d=d.astype(str);k=k.astype(str);sw=sw.astype(str);split=split.astype(str)
    fit=split=="train";cal=split=="cal"
    assert np.all(fit|cal) and set(d[fit]).issubset(DAYS[:5]) and set(d[cal]).issubset(DAYS[5:7])
    assert len(x)==len(set(k)) and x.shape==(len(k),64,64) and len(x)>0 and x.dtype==np.float32
    assert np.isfinite(x).all() and np.abs(x).max()<=1
    return x,d,k,sw,fit,cal


def modified(base,n,labels,dates,swaths,extra_days,extra_sw,seed):
    null=base.copy();rep=base.copy()
    choose_rng=np.random.default_rng(71011+seed)
    queue_rng=np.random.default_rng(77911+seed)
    map_rng=np.random.default_rng(87611+seed)
    report={}
    for d in DAYS[:5]:
        for s in ("1","2","3"):
            name=d+"/IW"+s
            condition=(dates[base]==d)&(labels[base]==0)&(swaths[base]==s)
            slots=np.flatnonzero(condition.ravel())
            extra=np.flatnonzero((extra_days==d)&(extra_sw==s))
            known=np.flatnonzero((dates==d)&(labels==0)&(swaths==s))
            take=len(slots)//2 if len(extra) and len(known) else 0
            details=dict(negative_slots=len(slots),available_weak=len(extra),available_identified=len(known),replaced_slots=take)
            if take:
                chosen=np.sort(choose_rng.choice(slots,size=take,replace=False))
                order=np.concatenate([queue_rng.permutation(extra) for _ in range((take+len(extra)-1)//len(extra))])[:take]
                matched=dict(zip(extra,map_rng.choice(known,size=len(extra),replace=True)))
                null.ravel()[chosen]=n+order
                rep.ravel()[chosen]=[matched[idx] for idx in order]
                details.update(observed_distinct_weak=len(set(order)),distinct_control_replacements=len(set(rep.ravel()[chosen])))
            report[name]=details
    selects=null>=n
    assert selects.any() and np.all(labels[base[selects]]==0) and np.all(labels[rep[selects]]==0)
    assert np.array_equal(base[~selects],rep[~selects]) and np.array_equal(base[~selects],null[~selects])
    assert np.array_equal(dates[rep],dates[base]) and np.array_equal(swaths[rep],swaths[base])
    assert np.array_equal(extra_days[null[selects]-n],dates[base[selects]]) and np.array_equal(extra_sw[null[selects]-n],swaths[base[selects]])
    return {"empty":null,"repeated_nonship":rep}, report


def fit(x,y,plan,prior,seed):
    torch.manual_seed(seed)
    model=Net()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    tx=torch.from_numpy(x[:,None]);ty=torch.from_numpy(y.astype("f4"));w=torch.tensor(prior)
    for ix in plan:
        loss=F.binary_cross_entropy_with_logits(model(tx[ix]),ty[ix],pos_weight=w)
        opt.zero_grad();loss.backward();opt.step()
    return model.eval()


def main(data,stage):
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    x,y,d,sw,k,plans,w=source_data(data)
    cache=data/HERE.name;cache.mkdir(exist_ok=True,parents=True)
    n=len(y);meta={};schedules={};baseline_error={}
    if stage=="new":
        ex,ed,ek,es,ef,ec=empty_views(data)
        assert set(k).isdisjoint(ek)
        # Only earlier training views are concatenated; calibration windows never enter optimizer tensors.
        ed,es=ed[ef],es[ef]
        x=np.concatenate((x,ex[ef]))
        y=np.r_[y,np.zeros(ef.sum(),dtype=y.dtype)]
    for seed in SEEDS:
        base=plans[seed]
        if stage=="reference":arms={"original":base}
        else:
            arms,meta[str(seed)]=modified(base,n,y[:n],d,sw,ed,es,seed)
        for arm,ix in arms.items():
            assert ix.shape==(120,32) and np.array_equal(y[ix],y[base])
            model=fit(x,y,ix,w,seed)
            if arm=="original":
                ref=torch.load(data/"native_rd_bag_sar_transfer"/"derived"/f"expanded_{seed}.pt",map_location="cpu",weights_only=True)
                worst=max(float((v-ref[q]).abs().max()) for q,v in model.state_dict().items())
                assert worst==0.
                baseline_error[str(seed)]=worst
            torch.save(model.state_dict(),cache/f"{arm}_{seed}.pt")
            name=arm+"_"+str(seed)
            schedules[name]=dict(steps=len(ix),slots=ix.size,positive_slots=int(y[ix].sum()),
                negative_slots=int((y[ix]==0).sum()),weak_slots=int((ix>=n).sum()),
                unique_training_windows=len(np.unique(ix)),unique_weak_windows=len(np.unique(ix[ix>=n])),
                unique_known_windows=len(np.unique(ix[ix<n])),
                schedule_sha256=hashlib.sha256(ix.astype("<i8").tobytes()).hexdigest())
            np.save(cache/(name+"_schedule.npy"),ix)
            print(name,flush=True)
    save(HERE/(stage+"_training.json"),dict(schedules=schedules,original_weights_max_abs_difference=baseline_error,
        by_date_and_swath=meta,seeds=list(SEEDS),fitted_parameters=sum(p.numel() for p in Net().parameters()),
        fit_domain="focused VH only",source_positive_weight=w,extra_known_target_labels=0))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["reference","new"]);p.add_argument("data",type=Path)
    a=p.parse_args();main(a.data,a.stage)

