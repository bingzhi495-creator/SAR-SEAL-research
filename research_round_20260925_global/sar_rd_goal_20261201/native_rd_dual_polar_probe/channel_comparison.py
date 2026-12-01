"""Compare same-object single- and dual-polarization AUC and decisions at their frozen calibration cuts."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"native_rd_large_sar"))
from validate import auc, DAYS


def main(data):
    with np.load(data/HERE.name/"inputs.npz") as z:
        assert np.all(z["mask"]) and len(z["mask"])==531
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as z:
        y,day=z["y"],z["day"]
    far=np.load(data/"native_rd_crop_classification/derived/far.npy")
    late=np.isin(day,DAYS)
    by=[np.flatnonzero((day==d)&(y==c)) for d in DAYS for c in (0,1)]
    rng=np.random.default_rng(6042)
    sampled=np.concatenate([rng.choice(v,size=(1500,len(v)),replace=True) for v in by],axis=1)
    models={}
    for module in ("native_rd_large_sar",HERE.name):
        path=HERE.parent/module
        cuts=json.loads((path/"thresholds.json").read_text())
        with np.load(data/module/"scores.npz") as z: models[module]=(cuts,{k:z[k] for k in z.files})
    base,dual=models.values()
    out={}
    for k in dual[1]:
        sa,sb=base[1][k],dual[1][k]
        ta,tb=base[0][k]["training_view_july"],dual[0][k]["training_view_july"]
        stats={}
        for name,m in (("later",late),("later_far",far)):
            q=y[m].astype(bool)
            new,old=sb[m]>=tb,sa[m]>=ta
            stats[name]=dict(dual_minus_single_auc=float(auc(q,sb[m])-auc(q,sa[m])),
                added_ship=int((q&new&~old).sum()),lost_ship=int((q&~new&old).sum()),
                added_nonship_as_ship=int((~q&new&~old).sum()),cleared_nonship=int((~q&~new&old).sum()))
        delta=np.asarray([auc(y[i],sb[i])-auc(y[i],sa[i]) for i in sampled])
        stats["late_three_date_conditional_95pct"]=np.quantile(delta,[.025,.975]).tolist()
        out[k]=stats
    (HERE/"channel_comparison.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    main(p.parse_args().data)

