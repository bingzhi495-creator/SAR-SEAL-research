"""Measure current RD CNN sensitivity to published-length exposure under fixed fits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/"native_rd_parent_teacher"
sys.path.insert(0,str(PARENT))
from evaluate import best_at_recall, checkpoint, minimum_ship_hits, require_parent_counts, FIT, HELD
from models import CompactCNN, balanced_batches, guard_scores, predict
from train import BATCH, SEEDS, cohort_metadata, configure_torch, read_prefix

METHODS=("rd_180","rd_100_exposure","rd_300_exposure","rd_100_lower_lr","pool3_guard")


def data_view(path, total, n_fit, n_rows):
    with zipfile.ZipFile(path) as f:
        y=read_prefix(f,"y",total_n=total,take_n=n_fit,tail_shape=(),dtype=np.dtype("<i4"))
        rd=read_prefix(f,"rd",total_n=total,take_n=n_rows,tail_shape=(128,33),dtype=np.dtype("<f4"))
    assert np.isfinite(rd).all() and np.max(np.abs(rd))<=1.
    return torch.from_numpy(rd).unsqueeze(1),y


def batches_for(y,seed,n):
    first=balanced_batches(y,seed,180,BATCH)
    if n==180:
        return first
    extra=balanced_batches(y,seed+1729,n-180,BATCH)
    return np.concatenate((first,extra),axis=0)


def balanced_loss(y,score):
    point=np.logaddexp(0.,score)-y*score
    return float(.5*(point[y==0].mean()+point[y==1].mean()))


def trajectory(x,y,query,steps,rate,seed):
    torch.manual_seed(seed)
    model=CompactCNN()
    optimizer=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=.01)
    target=torch.as_tensor(y,dtype=torch.float32)
    assessed={}
    for count,batch in enumerate(batches_for(y,seed,max(steps)),start=1):
        optimizer.zero_grad(set_to_none=True)
        loss=F.binary_cross_entropy_with_logits(model(x[batch]),target[batch])
        loss.backward()
        optimizer.step()
        if count in steps:
            model.eval()
            assessed[count]=(predict(model,query),balanced_loss(y,predict(model,x)))
            model.train()
    return assessed


def fold(path,total,n_fit,train_ids,query_ids):
    rd,y=data_view(path,total,n_fit,max(n_fit,int(max(query_ids))+1))
    x,q=rd[train_ids],rd[query_ids]
    y=y[train_ids]
    e100,e300=(ceil(k*len(y)/BATCH) for k in (100,300))
    assert 180<e100<e300
    predictions=np.empty((len(METHODS),len(SEEDS),len(q)),dtype=np.float64)
    losses=[]
    control=guard_scores(q.numpy()[:,0])[1]
    for i,seed in enumerate(SEEDS):
        primary=trajectory(x,y,q,(180,e100,e300),.002,seed)
        lower=trajectory(x,y,q,(e100,),.0005,seed)
        kept=[primary[180],primary[e100],primary[e300],lower[e100]]
        predictions[:4,i]=[v[0] for v in kept]
        predictions[4,i]=control
        losses.append([v[1] for v in kept])
    return predictions,{"train_size":len(y),"steps":[180,e100,e300,e100],"lr":[.002,.002,.002,.0005],
                        "balanced_fit_loss_by_seed":losses}


def oof_job(path,total,n_fit,days,hold):
    i=np.flatnonzero(days==hold)
    fit=np.flatnonzero(days!=hold)
    scores,record=fold(path,total,n_fit,fit,i)
    return str(hold),i,scores,record


def write(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def run(path,output,workers):
    started=time.perf_counter()
    rows,n_fit=cohort_metadata(path)
    d,iw=rows["day"][:n_fit],rows["iw"][:n_fit]
    total=len(rows["day"])
    _,y=data_view(path,total,n_fit,n_fit)
    require_parent_counts(y,d,FIT,(93,44))
    scores=np.full((len(METHODS),len(SEEDS),n_fit),np.nan)
    details={}
    with ProcessPoolExecutor(max_workers=workers,initializer=configure_torch) as pool:
        from concurrent.futures import as_completed
        jobs=[pool.submit(oof_job,path,total,n_fit,d,group) for group in np.unique(d)]
        for job in as_completed(jobs):
            group,i,z,rec=job.result()
            scores[:,:,i]=z
            details[group]=rec
            print("OOF done",group,rec["steps"],flush=True)
    assert np.isfinite(scores).all()
    rules={}
    for arm,z in zip(METHODS,scores,strict=True):
        value=z.mean(axis=0)
        threshold,fit=best_at_recall(y,value,minimum_ship_hits(int(y.sum())))
        rules[arm]=dict(threshold=threshold,fit_fold_out_point=fit,
                        oof_balanced_log_loss=None if arm=="pool3_guard" else balanced_loss(y,value))
    old=json.loads((PARENT/"threshold_lock.json").read_bytes())["arms"]["rd_cnn"]
    assert rules["rd_180"]["threshold"]==old["threshold"]
    assert rules["rd_180"]["fit_fold_out_point"]==old["fit_fold_out_point"]
    bundle=dict(protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                rules=rules,fit_parent_folds=dict(sorted(details.items())),seeds=list(SEEDS),
                holdout_used_for_choice=False,rd_180_matches_prior_lock=True,formal_confirmation_scored=False)
    lock_path=output/"lock.json"
    write(lock_path,bundle)
    print("Locked five methods before held scoring.",flush=True)
    held=rows["split"]=="held"
    indexes=np.flatnonzero(held)
    pred,last=fold(path,total,n_fit,np.arange(n_fit),indexes)
    with np.load(path,allow_pickle=False) as archive:
        actual=archive["y"][held]
    dates,wave=rows["day"][held],rows["iw"][held]
    require_parent_counts(actual,dates,HELD,(119,37))
    report={name:checkpoint(actual,seed_scores,dates,wave,rules[name]["threshold"])
            for name,seed_scores in zip(METHODS,pred,strict=True)}
    earlier=json.loads((PARENT/"results.json").read_bytes())["results"]["parent_held"]["rd_cnn"]
    assert report["rd_180"]==earlier
    write(output/"results.json",dict(lock_sha256=sha256(lock_path.read_bytes()).hexdigest(),held=report,
                                      full_fit=last,rd_180_matches_prior_aggregate=True,
                                      formal_confirmation_scored=False))
    print(f"Done in {time.perf_counter()-started:.1f}s",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort",type=Path)
    parser.add_argument("--out",type=Path,default=HERE)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--verify",action="store_true")
    a=parser.parse_args()
    assert 1<=a.workers<=4
    configure_torch()
    if a.verify:
        with TemporaryDirectory(prefix="verify_native_rd_budget_") as stage:
            replay=Path(stage)
            run(a.cohort,replay,a.workers)
            names=("lock.json","results.json")
            assert all((replay/name).read_bytes()==(a.out/name).read_bytes() for name in names)
        write(a.out/"verification.json",dict(byte_exact={n:sha256((a.out/n).read_bytes()).hexdigest() for n in names},
                                              formal_confirmation_scored=False))
    else:
        assert not (a.out/"lock.json").exists()
        run(a.cohort,a.out,a.workers)

