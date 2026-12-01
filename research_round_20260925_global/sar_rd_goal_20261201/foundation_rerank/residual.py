"""Select a 32-component SAR feature correction solely via leave-one-training-acquisition-out fits."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch

from rerank import extract, make_model, median_offset, training_targets

ALPHAS=(0.,.25,.5,1.)


def logits(props,ids):
    a=np.concatenate([props[k]["scores"] for k in ids]).clip(1.e-7,1-1.e-7)
    return np.log(a/(1-a))


def pca(train,other):
    a=torch.from_numpy(train).cuda()
    b=torch.from_numpy(other).cuda()
    mean=a.mean(dim=0);std=a.std(dim=0,unbiased=False).clamp_min(1.e-4)
    a=(a-mean)/std;b=(b-mean)/std
    torch.manual_seed(43)
    _,sv,v=torch.pca_lowrank(a,q=40,center=False,niter=2)
    basis=v[:,:32]/(sv[:32]/len(a)**.5).clamp_min(1.e-6)
    return (a@basis).cpu().numpy().astype("float64"),(b@basis).cpu().numpy().astype("float64")


def fit_scores(x,other,base,roles):
    x,b=pca(x,other)
    y=(roles=="ship").astype("float64")
    group=np.where(y,"ship",np.where(roles=="nonship","nonship","other"))
    weights=np.zeros(len(x))
    for k,f in (("ship",.5),("nonship",.25),("other",.25)):
        mask=group==k
        weights[mask]=f/mask.sum()
    def cost(theta):
        w,constant=theta[:-1],theta[-1]
        z=base+x@w+constant
        loss=(weights*(np.logaddexp(0.,z)-y*z)).sum()+.05*(w@w)
        d=weights*(expit(z)-y)
        grad=np.r_[x.T@d+.1*w,d.sum()]
        return loss,grad
    answer=minimize(cost,np.zeros(33),jac=True,method="L-BFGS-B",options={"maxiter":150,"ftol":1.e-10})
    if not answer.success:
        raise ValueError(answer.message)
    return b@answer.x[:-1]+answer.x[-1]


def rescore(props,ids,score):
    out={};start=0
    for k in ids:
        n=len(props[k]["scores"])
        out[k]={"boxes":props[k]["boxes"],"scores":score[start:start+n].tolist()}
        start+=n
    if start!=len(score):
        raise ValueError("Candidate count mismatch")
    return out


def performance(rec,props):
    roles=training_targets(rec,props)
    positives=len({obj["event"] for row in rec for obj in row["objects"] if obj["role"]=="ship"})
    lines=sorted(((s,r) for k,v in props.items() for s,r in zip(v["scores"],roles[k])),reverse=True)
    best=np.zeros(6);tp=fp=0
    for _,r in lines:
        if r=="ship":
            tp+=1
        elif r!="ignore":
            fp+=1
        if fp>5:
            break
        best[fp:]=tp
    return {"positive_references":positives,"tp_at_0_to_5_fp":best.astype(int).tolist(),
            "mean_low_fp_recall":float(best.mean()/positives)}


def main(a):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.30)
    net=make_model(a.checkpoint,"moco")
    rec=json.loads(a.records.read_text())
    props=json.loads(a.train_proposals.read_text())
    roles=training_targets(rec,props)
    by_id={r["id"]:r for r in rec}
    all_ids=sorted(props,key=int)
    acquisitions=sorted({r["scene"] for r in rec})
    if len(acquisitions)!=10 or len(all_ids)!=240:
        raise ValueError("Expected all development training acquisitions")
    folds=[]
    for scene in acquisitions:
        tr=[k for k in all_ids if by_id[k]["scene"]!=scene]
        va=[k for k in all_ids if by_id[k]["scene"]==scene]
        off=[median_offset(a.vv_train,tr),median_offset(a.vh_train,tr)]
        fx=extract(net,tr,props,a.vh_train,a.vv_train,off)
        gx=extract(net,va,props,a.vh_train,a.vv_train,off)
        tags=np.concatenate([roles[k] for k in tr])
        used=tags!="ignore"
        delta=fit_scores(fx[used],gx,logits(props,tr)[used],tags[used])
        base=logits(props,va)
        scores=[]
        for alpha in ALPHAS:
            fixed={k:props[k] for k in va} if alpha==0 else rescore(props,va,expit(base+alpha*delta))
            scores.append(performance([by_id[k] for k in va],fixed))
        folds.append({"acquisition":scene,"training_offsets":off,"results":scores})
        print("completed training fold",len(folds),flush=True)
    values=np.array([[r["mean_low_fp_recall"] for r in f["results"]] for f in folds])
    avg=values.mean(0);winner=int(np.argmax(avg))
    differences=values[:,[winner]]-values
    se=differences.std(0,ddof=1)/len(folds)**.5
    ix=next(i for i in range(len(ALPHAS)) if avg[winner]-avg[i]<=se[i]+1.e-12)
    alpha=ALPHAS[ix]
    choice={"alphas":list(ALPHAS),"macro_proxy":avg.tolist(),"difference_se_to_best":se.tolist(),
            "chosen":alpha,"folds":folds,"selection_scope":"training acquisitions only"}
    a.selection.write_text(json.dumps(choice,indent=2)+"\n",encoding="utf8")
    va_props=json.loads(a.val_proposals.read_text())
    if alpha:
        va=sorted(va_props,key=int)
        off=[median_offset(a.vv_train,all_ids),median_offset(a.vh_train,all_ids)]
        tags=np.concatenate([roles[k] for k in all_ids]);used=tags!="ignore"
        fx=extract(net,all_ids,props,a.vh_train,a.vv_train,off)
        gx=extract(net,va,va_props,a.vh_val,a.vv_val,off)
        delta=fit_scores(fx[used],gx,logits(props,all_ids)[used],tags[used])
        va_props=rescore(va_props,va,expit(logits(va_props,va)+alpha*delta))
    a.out.write_text(json.dumps(va_props),encoding="utf8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for opt in ("records","train-proposals","val-proposals","vv-train","vh-train","vv-val","vh-val","checkpoint","selection","out"):
        cli.add_argument("--"+opt,type=Path,required=True)
    main(cli.parse_args())
