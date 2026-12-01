"""Recompute interpolation and conditional ordering using independent sorting and pair counts."""
import argparse
from pathlib import Path

import numpy as np
import torch

from measure import ARMS,HERE,HISTORY,LATE_DAYS,PROBS,get,load_model,put,scores


def qs(x):
    x=np.sort(x.ravel().astype("f8"))
    at=(len(x)-1)*PROBS
    i=at.astype(int);frac=at-i
    return (1-frac)*x[i]+frac*x[np.ceil(at).astype(int)]


def direct(x, source, ref):
    keys=np.unique(source)
    levels=np.array([ref[source==v].mean() for v in keys])
    flat=x.ravel()
    hi=np.searchsorted(keys,flat,side="right").clip(1,len(keys)-1)
    lo=hi-1
    f=np.clip((flat-keys[lo])/(keys[hi]-keys[lo]),0.,1.)
    return ((1-f)*levels[lo]+f*levels[hi]).reshape(x.shape).astype("f4")


def audit(data):
    torch.set_num_threads(2)
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as z,np.load(data/"native_rd_bag_expansion/derived/extra.npz") as ex,np.load(data/"native_rd_bag_sar_transfer/derived/source.npz") as f,np.load(data/"native_rd_multiref_transfer/cohort.npz") as m:
        early=np.isin(z["day"],HISTORY);late=np.isin(z["day"],LATE_DAYS)
        src=qs(np.concatenate((z["x"][early],ex["x"])))
        dst=qs(np.concatenate((f["x"][early],f["extra_x"])))
        y=np.r_[z["y"][late],m["ships"]>0].astype(bool)
        day=np.r_[z["day"][late],m["day"]];sw=np.r_[z["swath"][late],m["swath"]]
        ids=z["key"][late][:12];xs=z["x"][late][:12]
    spec=get(HERE/"mapping.json")
    assert np.allclose(dst,spec["target"],atol=1e-13,rtol=0) and np.allclose(src,spec["domain"],atol=1e-13,rtol=0)
    model,_=load_model(data/"native_rd_bag_sar_transfer/derived","expanded")
    global_maps=np.stack([direct(a,src,dst) for a in xs])
    individual=np.stack([direct(a,qs(a),dst) for a in xs])
    spun=np.stack([a.ravel()[np.random.default_rng(7717+int(k)).permutation(4096)].reshape(64,64) for a,k in zip(global_maps,ids)])
    aggregate=get(HERE/"results.json")["arms"]
    rows={}
    with np.load(data/HERE.name/"scores.npz") as stored:
        for arm, x in zip(ARMS,(xs,global_maps,individual,spun)):
            s=stored[arm][:len(y)]
            err=float(np.max(abs(scores(model,x)-s[:len(x)])))
            assert err<2e-5
            groups={}
            for scope, indices in (("single",np.arange(len(y))<154),("all_known",np.ones(len(y),bool))):
                pairs=credit=0
                for d,w in sorted(set(zip(day,sw))):
                    mask=indices&(day==d)&(sw==w)
                    diff=s[mask&y,None]-s[mask&~y]
                    pairs+=diff.size
                    credit+=float((diff>0).sum()+.5*(diff==0).sum())
                groups[scope]=dict(pairs=pairs,auroc=credit/pairs if pairs else None)
            allpairs=s[y,None]-s[~y]
            naive=float(((allpairs>0).sum()+.5*(allpairs==0).sum())/allpairs.size)
            assert abs(naive-aggregate[arm]["all"]["known"]["image_auroc"])<1e-12
            rows[arm]=dict(sample_score_max_abs_error=err,within_date_swath=groups)
    put(HERE/"verification.json",dict(sorted_order_statistics_rebuilt_471_pairs=True,direct_interpolation_images=12,arms=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    audit(p.parse_args().data)
