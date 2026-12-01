"""Separate crop threshold calibration error from achievable discrimination on the fixed later sample."""
import argparse
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
LATE=("20200724","20200824","20200910")


def envelope(y,s):
    assert np.isfinite(s).all() and len(y)==len(s)
    positive=int(y.sum())
    order=np.argsort(-s,kind="stable")
    v=s[order]
    ends=np.r_[np.flatnonzero(v[1:]!=v[:-1]),len(y)-1]
    tp=np.cumsum(y[order],dtype=int)[ends]
    fp=ends+1-tp
    precision=tp/(tp+fp)
    recall=tp/positive
    def describe(i):
        return dict(tp=int(tp[i]),fp=int(fp[i]),precision=float(precision[i]),recall=float(recall[i]))
    # All points include the whole score group; there is no post-hoc splitting of ties.
    enough_precision=np.where(10*tp>=9*(tp+fp))[0]
    enough_recall=np.where(5*tp>=4*positive)[0]
    assert len(enough_recall)>0
    joint=bool(np.any((10*tp>=9*(tp+fp))&(5*tp>=4*positive)))
    if enough_precision.size:
        idx=int(enough_precision[np.argmax(recall[enough_precision])])
        left=describe(idx)
    else:left=None
    right=describe(int(enough_recall[np.argmax(precision[enough_recall])]))
    # Recheck all distinct thresholds directly on the original order.
    assert sum(1 for i in ends if ((y[s>=v[i]]).sum(),np.sum(y[s>=v[i]]==0))==
               (tp[np.searchsorted(ends,i)],fp[np.searchsorted(ends,i)]))==len(ends)
    return dict(any_joint=joint,highest_recall_at_precision90=left,highest_precision_at_recall80=right)


def main(data):
    base=data/"native_rd_crop_classification/derived"
    with np.load(base/"cohort.npz") as z:
        y,day=z["y"].astype(int),z["day"]
    test=np.isin(day,LATE)
    selected={d:day[test]==d for d in LATE}
    selected["later_three"]=np.ones(test.sum(),bool)
    with np.load(base/"scores.npz") as z:
        scores={k:z[k][test] for k in ("true","power","within_date_permuted")}
    with np.load(data/"native_rd_focus_transfer/scores.npz") as z:
        scores.update({k:z[k][test] for k in ("sar_on_rd","true_pair","same_date","same_date_same_class","sar_on_focus")})
    with np.load(data/"native_rd_range_pool/scores.npz") as z:
        scores.update({k:z[k] for k in z.files})
    with np.load(data/"native_rd_range_pool/scores_frequency_controls.npz") as z:
        scores.update({k:z[k] for k in z.files})
    stats={name:{k:envelope(y[test][m],s[m]) for k,m in selected.items()} for name,s in scores.items()}
    rec=dict(exploratory_evaluation_of_all_tied_thresholds=True,
        focused_only_reference="sar_on_focus uses focused SAR at inference; all other rows use RD power or its summary",
        no_sea_area_available=True,classes={d:dict(ship=int(y[test][m].sum()),nonship=int((y[test][m]==0).sum()))
        for d,m in selected.items()},models=stats)
    (HERE/"results.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    main(p.parse_args().data)
