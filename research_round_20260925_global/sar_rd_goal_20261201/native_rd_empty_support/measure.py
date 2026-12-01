"""Freeze source-domain thresholds before reading later native arrays."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import numpy as np
import torch

from fit_support import HERE,OLD,ARMS
from train import Net,DAYS,SEEDS,empty_views,save
from calibrate import locks,footprint_flags
from evaluate_native import input_cohorts,report
from ranking import rank


def prediction(data,arm,x):
    tx=torch.from_numpy(np.ascontiguousarray(x)[:,None])
    rows=[]
    with torch.inference_mode():
        for seed in SEEDS:
            model=Net()
            model.load_state_dict(torch.load(data/HERE.name/f"{arm}_{seed}.pt",weights_only=True,map_location="cpu"))
            model.eval()
            rows.append(torch.cat([model(t).sigmoid() for t in tx.split(64)]).numpy().astype("f8"))
    return {arm:np.mean(rows,axis=0),**{arm+"_"+str(seed):s for seed,s in zip(SEEDS,rows)}}


def calibrate(data):
    cache=data/HERE.name
    with np.load(data/"native_rd_bag_sar_transfer/derived/source.npz") as src:
        use=np.isin(src["day"],DAYS[5:7])
        y,key,x,cd=(src[k][use] for k in ("y","key","x","day"))
    ex,ed,ek,es,et,ec=empty_views(data)
    flags=footprint_flags(np.r_[key,ek[ec]])[0]["two_dates"]
    with np.load(cache/"support.npz") as q:full=q["high"][ec]
    xx=np.concatenate((x,ex[ec]))
    out={};private={};n=len(y)
    for arm in ARMS:
        for k,s in prediction(data,arm,xx).items():
            private[k]=s
            out[k]={}
            for name,allowed in (("image_only",np.ones(len(xx),bool)),("image_and_history",~flags)):
                rec=locks(y,s[:n],allowed[:n],s[n:],allowed[n:])
                cut=rec["cutoff_known_only"]
                rec["high_support_calibration_weak"]=dict(count=int(full.sum()),called=int((full&allowed[n:]&(s[n:]>=cut)).sum()))
                out[k][name]=rec
    save(HERE/"calibration.json",dict(models=out,positive_needed=58,known_rows=n,weak_rows=int(ec.sum()),high_support_weak=int(full.sum())))
    np.savez_compressed(cache/"calibration_scores.npz",known_y=y,flag=flags,**private)


def evaluate(data):
    cache=data/HERE.name
    locks_path=HERE/"calibration.json";cut=json.loads(locks_path.read_text())["models"]
    x,day,typ,y,flag,group,_=input_cohorts(data)
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as z:s=z["swath"][np.isin(z["day"],DAYS[-3:])]
    with np.load(data/"native_rd_multiref_transfer/cohort.npz") as z:m=z["swath"]
    with np.load(data/"native_rd_empty_chips/empty.npz") as z:e=z["swath"][(z["sea"]=="all_sea_both")&z["represented"]]
    swath=np.r_[s,m,e]
    assert len(x)==len(swath)==461
    out={};ordering={};priv={}
    for a in ARMS:
        for key,sc in prediction(data,a,x).items():
            ci=cut[key]["image_only"]["cutoff_known_only"];ch=cut[key]["image_and_history"]["cutoff_known_only"]
            out[key]=report(y,day,flag,group,typ,sc>=ci,(sc>=ch)&~flag,~flag,sc)
            ordering[key]={}
            for d,mask in {"all":np.ones(len(y),bool),**{d:day==d for d in DAYS[-3:]}}.items():
                ordering[key][d]={n:rank(y,sc,day,swath,mask,role) for n,role in (("known_nonship",0),("reference_empty",-1))}
            priv[key]=sc
    np.savez_compressed(cache/"held_scores.npz",**priv)
    save(HERE/"results.json",dict(locked_calibration_sha256=hashlib.sha256(locks_path.read_bytes()).hexdigest(),results=out,ordering=ordering,
        older_three_arms_with_their_original_locks="../native_rd_empty_training/results.json",weak_true_labels=None))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("stage",choices=["calibrate","evaluate"]);p.add_argument("data",type=Path)
    a=p.parse_args();torch.set_num_threads(2)
    (calibrate if a.stage=="calibrate" else evaluate)(a.data)

