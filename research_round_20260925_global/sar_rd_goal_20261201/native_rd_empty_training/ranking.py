"""Secondary threshold-free comparison of documented positive windows with two distinct reference strata."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from train import HERE,ARMS,DAYS,SEEDS,save


def rank(y,score,day,sw,mask,role):
    pos=np.flatnonzero(mask&(y==1));rest=np.flatnonzero(mask&(y==role))
    diff=score[pos,None]-score[rest]
    within=(day[pos,None]==day[rest])&(sw[pos,None]==sw[rest])
    wins=(diff>0)+.5*(diff==0)
    return dict(known_positive_windows=len(pos),comparison_windows=len(rest),
                probability_positive_ranks_higher=float(wins.mean()) if wins.size else None,
                same_date_swath_comparable_pairs=int(within.sum()),
                same_date_swath_probability_positive_ranks_higher=float(wins[within].mean()) if within.any() else None)


def main(data):
    cache=data/HERE.name
    with np.load(cache/"held_scores.npz") as f:h={k:f[k] for k in f.files}
    y,day=h["true_y"],h["day"]
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as f:s=f["swath"][np.isin(f["day"],DAYS[-3:])]
    with np.load(data/"native_rd_multiref_transfer/cohort.npz") as f:m=f["swath"]
    with np.load(data/"native_rd_empty_chips/empty.npz") as f:
        use=(f["sea"]=="all_sea_both")&f["represented"]
        e=f["swath"][use]
    sw=np.r_[s,m,e]
    assert len(sw)==len(y)==461
    scopes={"pooled":np.ones(len(y),bool),**{d:day==d for d in DAYS[-3:]}}
    results={}
    for arm in ARMS:
        for name in (arm,*(arm+"_"+str(s) for s in SEEDS)):
            results[name]={date:{label:rank(y,h[name],day,sw,mask,role) for label,role in
                (("known_positive_vs_known_nonship",0),("known_positive_vs_weak_empty",-1))} for date,mask in scopes.items()}
    save(HERE/"ranking.json",dict(exploratory_without_changing_any_threshold=True,methods=results,
        weak_empty_true_presence_unknown=True))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    main(p.parse_args().data)

