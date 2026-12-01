"""Quantify how much a source-only subswath class prior can predict without any RD pixels."""
import argparse
from pathlib import Path
import numpy as np
from range_pool import TRAIN,CAL,TEST,HERE,cutoff,metrics,save


def main(data):
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as z:
        y,d,sw=z["y"].astype(int),z["day"],z["swath"].astype(str)
    tr,ca=np.isin(d,TRAIN),np.isin(d,CAL)
    prior=(int(y[tr].sum())+1)/(int(tr.sum())+2)
    probabilities={}
    counts={}
    for wave in sorted(np.unique(sw[tr])):
        selected=tr & (sw==wave)
        pos=int(y[selected].sum())
        neg=int(selected.sum())-pos
        probabilities[wave]=(pos+1)/(pos+neg+2)
        counts[wave]=dict(ship=pos,nonship=neg)
    pred=np.array([probabilities.get(k,prior) for k in sw])
    pools={day:d==day for day in TEST}
    pools.update(pooled=np.isin(d,TEST))
    out={}
    for name,scores in (("constant",np.full(len(y),prior)),("source_swath",pred)):
        t=cutoff(y[ca],scores[ca])
        out[name]=dict(calibration_threshold=t,calibration=metrics(y[ca],scores[ca],t),
                       later={name:metrics(y[m],scores[m],t) for name,m in pools.items()})
    save(HERE/"metadata_results.json",dict(training_counts_by_subswath=counts,source_probabilities=probabilities,
         analysis="supplementary source-only Laplace-smoothed priors, no image inputs",models=out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    main(p.parse_args().data)
