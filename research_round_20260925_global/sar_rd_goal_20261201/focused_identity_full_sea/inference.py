"""Use the existing three archive-only focused SAR classifiers per arm; never fit on target data."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch
from sklearn.metrics import average_precision_score,roc_auc_score
from measure_windows import HERE,ROOT,EARLY,LATER,banks,get,put
sys.path.insert(0,str(ROOT/"gfw_candidate_transfer"))
from source import Net,predict

SEEDS=(11,29,47)
ARMS=("labelled","permuted")


def models(data):
    res={}
    for arm in ARMS:
        res[arm]=[]
        for seed in SEEDS:
            model=Net()
            model.load_state_dict(torch.load(data/"external_focused_objects"/f"model_{arm}_{seed}.pt",
                                  weights_only=True,map_location="cpu"),strict=True)
            res[arm].append(model.eval())
    return res


def probabilities(models,x):
    with torch.inference_mode():
        return np.mean([predict(m,x) for m in models],axis=0)


def source_check(data):
    torch.set_num_threads(2)
    x,y=[],[]
    cache=data/"external_focused_objects"
    for rec in get(ROOT/"external_focused_objects/admission.json"):
        if rec["source_holdout"]:
            with np.load(cache/rec["slc"]/"windows.npz") as f:x.append(f["x"]);y.append(f["y"])
    x,y=np.concatenate(x),np.concatenate(y)
    assert x.shape==(203,32,32) and y.sum()==128 and x.dtype==np.float32
    info={}
    for arm,group in models(data).items():
        score=probabilities(group,x)
        with np.load(cache/f"scores_{arm}.npz") as old:
            err=float(np.max(np.abs(score-old["source"])))
        assert err<1e-6
        auc=float(roc_auc_score(y,score))
        reference=get(ROOT/"external_focused_objects/results.json")["mean_scores"][arm]["source"]
        assert abs(reference["auroc"]-auc)<1e-12
        info[arm]=dict(auroc=auc,ap=float(average_precision_score(y,score)),max_probability_delta=err)
    put(HERE/"source_check.json",dict(holdout_ship=int(y.sum()),holdout_nonship=int((y==0).sum()),
        models=info,source_seeds=SEEDS,input_range=[float(x.min()),float(x.max())],input_dtype=str(x.dtype)))


def day_score(data,day,suffix):
    torch.set_num_threads(2)
    cache=data/HERE.name
    with np.load(cache/f"{day}{suffix}_rank.npz") as f:
        coords,valid,x=f["coords"],f["valid"],f["rank"]
    assert x.dtype==np.float32 and x.shape==(int(valid.sum()),32,32)
    if len(x):assert x.min()>-1 and x.max()<1
    lookup={tuple(c):i for i,c in enumerate(coords)}
    scores={}
    for arm,group in models(data).items():
        raw=np.full(len(coords),np.nan)
        if valid.any():raw[valid]=probabilities(group,x)
        assert np.all((raw[valid]>0)&(raw[valid]<1))
        scores[arm]=raw
    for scope,old in banks(data,day).items():
        ix=np.array([lookup[tuple(c)] for c in old[:,1:]])
        assert np.array_equal(old[:,1:],coords[ix])
        baseline=old[:,0]
        log_b=-np.logaddexp(0.,-baseline)
        fields=dict(baseline=baseline)
        complete=valid[ix]
        for arm,p in scores.items():
            lp=np.log(p[ix][complete])
            fused=log_b.copy()
            alone=log_b.copy()
            fused[complete]+=np.log(2.)+lp
            alone[complete]=lp
            fields[arm+"_product"]=fused
            fields[arm+"_only"]=alone
            assert np.array_equal(fused[~complete],log_b[~complete]) and np.array_equal(alone[~complete],log_b[~complete])
        np.savez_compressed(cache/f"{day}{suffix}_{scope}.npz",coords=coords[ix],complete=complete,**fields)
    print(day,int(valid.sum()),len(coords),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path);p.add_argument("stage",choices=("source",*EARLY,*LATER))
    p.add_argument("--vh-only",action="store_true");a=p.parse_args()
    source_check(a.data) if a.stage=="source" else day_score(a.data,a.stage,"_vh" if a.vh_only else "")
