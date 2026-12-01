"""Test label-free marginal alignment of focused SAR and same-chain native RD on fixed image weights."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"historical_site_replay"))
from predict_crop import load_model,scores
from footprints import LATE_DAYS,footprint_flags,metrics
from study import HISTORY,get,put

PROBS=np.linspace(0.,1.,257)
ARMS=("unchanged","global","per_chip","global_shuffle_pixels")


def monotone(a, domain, target):
    unique, ix, counts=np.unique(domain,return_index=True,return_counts=True)
    levels=np.add.reduceat(target,ix)/counts
    assert np.all(np.diff(levels)>=0)
    return np.interp(a,unique,levels).astype("f4")


def fit(data):
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as z, np.load(data/"native_rd_bag_expansion/derived/extra.npz") as ex, np.load(data/"native_rd_bag_sar_transfer/derived/source.npz") as f:
        mask=np.isin(z["day"],HISTORY)
        assert np.array_equal(z["key"],f["key"]) and np.array_equal(ex["key"],f["extra_key"])
        assert np.isin(ex["day"],HISTORY).all()
        source=np.concatenate((f["x"][mask],f["extra_x"]))
        native=np.concatenate((z["x"][mask],ex["x"]))
    assert source.shape==native.shape==(471,64,64)
    target,domain=[np.quantile(a,PROBS) for a in (source,native)]
    aligned=monotone(native,domain,target)
    # Quantile discrepancy approximates W1 on the 257 declared knots only.
    distances={k:float(np.mean(abs(np.quantile(a,PROBS)-target))) for k,a in (("ordinary",native),("mapped",aligned))}
    put(HERE/"mapping.json", dict(fit_chips=471,fit_dates=HISTORY,target=target.tolist(),domain=domain.tolist(),
        early_mean_absolute_quantile_difference=distances,uses_labels=False))


def evaluate(data):
    torch.set_num_threads(2)
    mapping=get(HERE/"mapping.json")
    target,domain=[np.array(mapping[k]) for k in ("target","domain")]
    threshold=get(HERE.parent/"historical_site_replay/crop_calibration.json")["models"]["focused_expanded_uniform"]["with_footprint"]["locks"]["recall80"]
    model,_=load_model(data/"native_rd_bag_sar_transfer/derived","expanded")
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as z, np.load(data/"native_rd_multiref_transfer/cohort.npz") as m, np.load(data/"native_rd_empty_chips/empty.npz") as e:
        late=np.isin(z["day"],LATE_DAYS)
        wet=(e["sea"]=="all_sea_both") & e["represented"]
        k=np.r_[z["key"][late],m["key"],e["key"][wet]]
        day=np.r_[z["day"][late],m["day"],e["day"][wet]]
        x=np.concatenate((z["x"][late],m["x"],e["view"][wet]))
        kind=np.r_[np.repeat("single",int(late.sum())),np.repeat("multi",len(m["key"])),np.repeat("empty",int(wet.sum()))]
        y=np.r_[z["y"][late],m["ships"]>0,np.zeros(wet.sum(),int)].astype(bool)
        mixed=np.r_[np.zeros(late.sum(),bool),(m["ships"]>0)&(m["nonships"]>0),np.zeros(wet.sum(),bool)]
    assert len(set(k))==len(k)==461
    veto=footprint_flags(k)[0]["two_dates"]
    ag={}
    g=monotone(x,domain,target)
    per=np.stack([monotone(img,np.quantile(img,PROBS),target) for img in x])
    order=[np.random.default_rng(7717+int(key)).permutation(4096) for key in k]
    shuffled=np.stack([v.ravel()[o].reshape(64,64) for v,o in zip(g,order)])
    assert np.array_equal(np.sort(g.reshape(len(g),-1),axis=1),np.sort(shuffled.reshape(len(g),-1),axis=1))
    hold_scales={};rows={}
    for arm,view in zip(ARMS,(x,g,per,shuffled)):
        score=scores(model,view)
        positive=score>=threshold
        ag[arm]={}
        for scope,mask in {"all":np.ones(len(k),bool),**{d:day==d for d in LATE_DAYS}}.items():
            record={}
            for schema,idx in {"single":kind=="single","multi":kind=="multi","known":kind!="empty",
                    "mixed":mixed,"reference_empty":kind=="empty"}.items():
                take=mask&idx
                rec={"chips":int(take.sum())}
                if schema=="reference_empty":
                    rec.update(image_called=int(positive[take].sum()),with_history_called=int((positive & ~veto)[take].sum()))
                else:
                    rec.update(image=metrics(y[take],positive[take]),with_history=metrics(y[take],(positive&~veto)[take]),
                        image_auroc=float(roc_auc_score(y[take],score[take])) if len(np.unique(y[take]))==2 else None)
                record[schema]=rec
            ag[arm][scope]=record
        hold_scales[arm]={s:float(np.mean(abs(np.quantile(view[kind==s],PROBS)-target))) for s in ("single","multi","empty")}
        rows[arm]=score
    original=ag["unchanged"]["all"]
    assert original["single"]["image"]["tp"]==90 and original["single"]["image"]["fp"]==41
    assert original["multi"]["image"]["tp"]==70 and original["multi"]["image"]["fp"]==34
    assert original["reference_empty"]["image_called"]==170
    out=data/HERE.name
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/"scores.npz",**rows)
    put(HERE/"results.json",dict(fixed_threshold=threshold,mean_absolute_quantile_difference_from_early_focus=hold_scales,
        original_control_reproduced=True,permutes_pixels_within_chip=True,arms=ag))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","evaluate"));p.add_argument("data",type=Path)
    args=p.parse_args()
    (fit if args.stage=="fit" else evaluate)(args.data)
