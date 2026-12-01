"""Compare only ship/nonship pairs from the same held-out date and physical subswath."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from range_pool import HERE,TEST,save


def grouped(y,s,masks):
    earned,pairs=0.,0
    counts=[]
    for name,m in masks.items():
        p=s[m&(y==1)]
        n=s[m&(y==0)]
        number=len(p)*len(n)
        if not number:
            counts.append(dict(group=name,ships=len(p),nonships=len(n),pairs=0,auc=None))
            continue
        diff=p[:,None]-n[None,:]
        net=np.count_nonzero(diff>0)+.5*np.count_nonzero(diff==0)
        auc=net/number
        assert abs(auc-roc_auc_score(y[m],s[m]))<1e-12
        earned+=net
        pairs+=number
        counts.append(dict(group=name,ships=len(p),nonships=len(n),pairs=number,auc=auc))
    return dict(weighted_auc=earned/pairs if pairs else None,comparable_pairs=pairs,groups=counts)


def main(data):
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as z:
        idx=np.isin(z["day"],TEST)
        day,sw,y=z["day"][idx],z["swath"][idx],z["y"][idx].astype(int)
    groups={f"{date}_IW{w}":(day==date)&(sw==w) for date in TEST for w in sorted(set(sw))}
    score={}
    for name in ("scores.npz","scores_frequency_controls.npz"):
        with np.load(data/HERE.name/name) as z:
            score.update({key:z[key] for key in z.files})
    with np.load(data/"native_rd_crop_classification/derived/scores.npz") as z:
        score.update(original_rd_cnn=z["true"][idx],power_peak=z["power"][idx])
    out={k:grouped(y,s,groups) for k,s in score.items()}
    assert all(v["comparable_pairs"]==672 for v in out.values())
    save(HERE/"strata_results.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    main(p.parse_args().data)
