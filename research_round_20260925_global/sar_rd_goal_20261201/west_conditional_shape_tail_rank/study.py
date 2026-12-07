"""Fit equal-budget residual heads for ship/nonship conditional ranking."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
EARLY=("20200719","20200724")
LATE=("20200824","20200910")
SEEDS=(71,137,223)
UPDATES=300
ARMS=("power_control","conditional_shape","permuted_shape")
BASE="power_logistic"


def load(data, names, expected):
    groups=[]
    for day,n in zip(names,expected,strict=True):
        file=data/f"{day}_features.npz"
        with np.load(file,allow_pickle=False) as source:
            x,y=source["refs"].astype(np.float64),source["role"].astype(bool)
        if x.shape!=(n,26) or y.shape!=(n,) or not np.isfinite(x).all():
            raise ValueError("Published actual radar feature cohort does not match its receipt")
        groups.append((x,y,np.full(n,day),sha256(file.read_bytes()).hexdigest()))
    return (np.concatenate([record[j] for record in groups]) for j in range(3)), {key:value[3] for key,value in zip(names,groups,strict=True)}


def weights(y, date):
    n=len(y)
    out=np.zeros(n,dtype=np.float64)
    groups=np.unique(date)
    for d in groups:
        for role in (False,True):
            where=(date==d)&(y==role)
            if not where.any():
                raise ValueError("Fit requires explicitly verified ships and nonships on each date")
            out[where]=n/(2*len(groups)*where.sum())
    return out


def find_pairs(y, date, base):
    grouped=[]
    for day in np.unique(date):
        ships=np.flatnonzero((date==day)&y)
        other=np.flatnonzero((date==day)&~y)
        floor=np.quantile(base[other],.75)
        negatives=other[base[other]>=floor]
        left,right=np.where(abs(base[ships,None]-base[negatives][None,:])<=1.)
        if not len(left):
            raise ValueError("No hard nonship has same-day close power support")
        grouped.append((torch.from_numpy(ships[left]),torch.from_numpy(negatives[right])))
    return grouped


def attach(feature, y, date):
    average=feature.mean(axis=0)
    scale=np.maximum(feature.std(axis=0),1e-8)
    z=(feature-average)/scale
    p=LogisticRegression(C=1,solver="lbfgs",max_iter=1000,tol=1e-8)
    p.fit(z[:,24:],y,sample_weight=weights(y,date))
    ridge=Ridge(alpha=1).fit(z[:,24:],z[:,:24])
    residual=z[:,:24]-ridge.predict(z[:,24:])
    residual_scale=np.maximum(residual.std(axis=0),1e-8)
    return dict(average=average,scale=scale,ridge=ridge,residual_scale=residual_scale,p=p)


def readout(feature,prep):
    z=(feature-prep["average"])/prep["scale"]
    residual=(z[:,:24]-prep["ridge"].predict(z[:,24:]))/prep["residual_scale"]
    value=prep["p"].decision_function(z[:,24:])
    return np.column_stack((residual,z[:,24:])), value


def array_for(x, scores, date, arm, seed, fit):
    out=x.copy()
    if arm=="power_control":
        out[:,:24]=0.
    elif arm=="permuted_shape" and fit:
        random=np.random.default_rng(seed+925)
        for day in np.unique(date):
            ids=np.flatnonzero(date==day)
            ids=ids[np.argsort(scores[ids],kind="stable")]
            for group in np.array_split(ids,4):
                out[group,:24]=x[random.permutation(group),:24]
    return torch.tensor(out,dtype=torch.float64)


def digest(model):
    fingerprint=sha256()
    for param in model.parameters():
        fingerprint.update(param.detach().numpy().astype("<f8").tobytes())
    return fingerprint.hexdigest()


def train(feature, y, days, prep, arm, seed, pairs):
    x, b=readout(feature,prep)
    inp=array_for(x,b,days,arm,seed,True)
    z=torch.tensor(b,dtype=torch.float64)
    labels=torch.tensor(y.astype(np.float64),dtype=torch.float64)
    w=torch.tensor(weights(y,days),dtype=torch.float64)
    torch.manual_seed(seed)
    model=nn.Sequential(nn.Linear(26,12),nn.Tanh(),nn.Linear(12,1)).double()
    with torch.no_grad():
        model[-1].weight.zero_()
        model[-1].bias.zero_()
    initial=digest(model)
    opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.03)
    loss0=None
    for _ in range(UPDATES):
        opt.zero_grad(set_to_none=True)
        residual=torch.tanh(model(inp)[:,0])
        score=z+residual
        ce=(F.binary_cross_entropy_with_logits(score,labels,reduction="none")*w).mean()
        rank=torch.stack([F.softplus(score[neg]-score[pos]+.1).mean() for pos,neg in pairs]).mean()
        loss=ce+rank+.1*(residual.square()*w).mean()
        if loss0 is None:
            loss0=float(loss.detach())
        loss.backward()
        opt.step()
    if not np.isfinite(float(loss.detach())) or float(loss.detach())>=loss0:
        raise ValueError("Equal-budget head failed to improve its training objective")
    return model.eval(),{"initial":initial,"fit":digest(model),"updates":UPDATES,"parameters":sum(p.numel() for p in model.parameters()),
                         "train_events":len(y),"initial_loss":loss0,"final_loss":float(loss.detach())}


def score_cases(in_train, incoming, train_dates):
    x,y,dates=in_train
    prep=attach(x,y,dates)
    _,base=readout(x,prep)
    pairs=find_pairs(y,dates,base)
    z,b=readout(incoming,prep)
    all_scores={BASE:b}
    all_records={}
    for arm in ARMS:
        series,details=[],[]
        for seed in SEEDS:
            model,ledger=train(x,y,dates,prep,arm,seed,pairs)
            with torch.inference_mode():
                inp=array_for(z,b,train_dates,arm,seed,False)
                residual=torch.tanh(model(inp)[:,0]).numpy()
            if np.max(abs(residual))>1:
                raise ValueError("Residual limit changed")
            series.append(b+residual)
            details.append(ledger|{"seed":seed})
        all_records[arm]=details
        all_scores[arm]=np.mean(series,axis=0)
    for j in range(len(SEEDS)):
        assert len({rows[j]["initial"] for rows in all_records.values()})==1
    return all_scores,all_records,[len(a) for a,_ in pairs]


def choose(scores,y,days):
    thresholds=np.r_[np.unique(scores),np.nextafter(scores.max(),np.inf)]
    budgets={d:int(((days==d)&~y).sum()//20) for d in np.unique(days)}
    accepted=[]
    for value in thresholds:
        mask=scores>=value
        if any(int((mask&~y&(days==d)).sum())>limit for d,limit in budgets.items()):
            continue
        matched=int((mask&y).sum())
        accepted.append((matched,float(value)))
    count,cut=max(accepted)
    return {"cut":cut,"accepted_ship_count":count,"explicit_nonship_budget_by_date":budgets,
            "passes_any_calibration_ship":count>0}


def measurements(score,y,cut):
    pred=score>=cut
    minimum=int(np.ceil(.8*int(y.sum())))
    feasible=[]
    for s in np.unique(score):
        cand=score>=s
        yes=int((cand&y).sum())
        if yes>=minimum:
            feasible.append((int((cand&~y).sum()),-yes))
    fp,neg_tp=min(feasible)
    return {"ships":int(y.sum()),"explicit_nonships":int((~y).sum()),
            "roc_auc":float(roc_auc_score(y,score)),"average_precision":float(average_precision_score(y,score)),
            "partial_auc_at_5pct":float(roc_auc_score(y,score,max_fpr=.05)),
            "frozen_point":{"ships":int((pred&y).sum()),"explicit_nonships":int((pred&~y).sum())},
            "retrospective_80pct_min_nonships":{"ships":-neg_tp,"explicit_nonships":fp}}


def save(path,j):
    body=(json.dumps(j,allow_nan=False,indent=2,sort_keys=True)+"\n").encode()
    with path.open("xb") as f:f.write(body)
    return sha256(body).hexdigest()


def run(data,destination):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src,early_hash=load(data,EARLY,(172,145))
    x,y,days=src
    if (int(y.sum()),int((~y).sum()))!=(153,164):
        raise ValueError("Training identities differ from their public aggregate")
    variants={arm:np.zeros(len(y)) for arm in (BASE,*ARMS)}
    folds={}
    for day in EARLY:
        evaluation=days==day
        v,ledger,pairs=score_cases((x[~evaluation],y[~evaluation],days[~evaluation]),x[evaluation],days[evaluation])
        for arm,result in v.items():variants[arm][evaluation]=result
        folds[day]={"training_days":sorted(set(days[~evaluation])),"calibration_rows":int(evaluation.sum()),
                    "training_pair_counts":pairs,"fit":ledger}
    lock={name:choose(pred,y,days) for name,pred in variants.items()}
    locked=save(destination/"calibration.json",{"protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                "source_early_sha256":early_hash,"working_points":lock,"folds":folds,"late_labels_opened":False,
                "training_cohort":{"ships":int(y.sum()),"nonships":int((~y).sum())}})
    print("Calibration holdout cutoffs locked",locked,flush=True)
    late,late_hash=load(data,LATE,(143,248))
    a,label,day=late
    if (int(label.sum()),int((~label).sum()))!=(165,226):
        raise ValueError("Late identities differ from earlier study")
    held,ledger,pairs=score_cases((x,y,days),a,day)
    rows={}
    for d,mask in (("pooled",np.ones(len(label),dtype=bool)),*((s,day==s) for s in LATE)):
        rows[d]={arm:measurements(v[mask],label[mask],lock[arm]["cut"]) for arm,v in held.items()}
    result={"frozen_calibration_sha256":locked,"later_input_commitments":late_hash,
            "final_fit":ledger,"final_fit_pair_counts":pairs,"outcomes":rows,
            "formal_independently_scoreable_water_km2":0,"individual_features_or_scores_written":0}
    return save(destination/"results.json",result)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--output-dir",type=Path,default=HERE)
    args=p.parse_args()
    print(run(args.data,args.output_dir))
