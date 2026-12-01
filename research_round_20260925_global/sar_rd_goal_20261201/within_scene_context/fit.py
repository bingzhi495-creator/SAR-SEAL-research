"""Train matched-capacity contextual readouts using only the two July training interiors."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit,log_expit
from sklearn.metrics import roc_auc_score
from context import HERE,EARLY,LATE,bank,out

ARMS=("center","coverage","density","context","null271","null619")


def matrix(src,arm):
    x=src["x"].copy()
    if arm.startswith("null"):x[:,3:]=x[src["perm"+arm[4:]],3:]
    return x


def allowed(arm):
    return {"center":[0],"coverage":[0,1,2],"density":[0,1,2,3,7]}.get(arm,list(range(11)))


def selected(data,day):
    from compare import training_rows
    _,wanted,y,_=training_rows(day,data)
    with np.load(data/"peak_aligned_identity"/f"{day}_blind.npz") as z:
        raw=z["features"]
    index=defaultdict(list)
    for i,row in enumerate(raw):index[row.tobytes()].append(i)
    picks=[index[row.tobytes()] for row in wanted]
    assert all(len(v)==1 for v in picks)
    ix=np.array([v[0] for v in picks])
    assert np.array_equal(raw[ix],wanted) and len(set(ix))==len(y)
    return ix,y.astype(bool)


def fit_head(x,y,weight):
    w=np.zeros(11);b=0.
    for _ in range(160):
        residual=(expit(x@w+b)-y)*weight
        w-=.15*(x.T@residual+.01*w)
        b-=.15*residual.sum()
    return np.r_[w,b]


def main(data,project):
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project)
    sys.path.insert(0,str(HERE.parent/"peak_aligned_identity"))
    cache=data/HERE.name
    portions=defaultdict(list);labels=[];counts={}
    for day in EARLY:
        ix,y=selected(data,day)
        with np.load(cache/f"{day}_train_input.npz") as z:
            valid=z["ok"][ix]
            counts[day]={"prior_ship_peak":int(y.sum()),"prior_nonship_peak":int((~y).sum()),
                         "eligible_ship_peak":int(y[valid].sum()),"eligible_nonship_peak":int((~y[valid]).sum())}
            labels.append(y[valid])
            for arm in ARMS:portions[arm].append(matrix(z,arm)[ix[valid]])
    y=np.concatenate(labels)
    arrays={k:np.vstack(v) for k,v in portions.items()}
    mean=arrays["context"].mean(0);scale=np.maximum(arrays["context"].std(0),.05)
    state={"mean":mean,"scale":scale}
    weight=np.where(y,.5/y.sum(),.5/(~y).sum())
    assert np.isclose(weight.sum(),1)
    summary={}
    for arm,values in arrays.items():
        z=(values-mean)/scale
        z[:,list(set(range(11))-set(allowed(arm)))]=0.
        w=fit_head(z,y,weight)
        state[arm]=w
        summary[arm]={"enabled_feature_columns":allowed(arm),
                      "in_sample_auc":float(roc_auc_score(y,z@w[:-1]+w[-1]))}
    np.savez(cache/"linear.npz",**state)
    out("training.json",dict(by_date=counts,features_per_head=11,steps=160,actual_class_weight=[.5,.5],fits=summary))
    for day in (*EARLY,*LATE):
        for scope in (("cal",) if day in EARLY else ("full","sub")):
            with np.load(cache/f"{day}_{scope}_input.npz") as source:
                orig=bank(data,day,scope)
                ok=source["ok"]
                result={"base":orig}
                for arm in ARMS:
                    x=(matrix(source,arm)-mean)/scale
                    w=state[arm]
                    call=orig.copy()
                    call[ok,0]+=log_expit(x[ok]@w[:-1]+w[-1])
                    assert np.array_equal(call[~ok],orig[~ok])
                    result[arm]=call[np.argsort(-call[:,0],kind="stable")]
                np.savez(cache/f"{day}_{scope}_scores.npz",**result)
    print(counts,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("project",type=Path)
    a=p.parse_args();main(a.data,a.project)
