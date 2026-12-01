"""Replay all later model calls and verify both input paths on the same public recorded samples."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.fft import fft, fftshift
import torch
from predict import HERE,load_model,prepare_input,scores
from prepare import native_locations


def main(data,study):
    torch.set_num_threads(2)
    other=data/"native_rd_bag_sar_transfer/derived"
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as z:
        day,keys,all_views,y=[z[k] for k in ("day","key","x","y")]
    test=np.isin(day,("20200724","20200824","20200910"))
    summary={}
    with np.load(other/"held_scores.npz") as old:
        for arm in ("single","expanded"):
            group,t=load_model(other,arm)
            score=scores(group,all_views[test])
            ref=old["rd_"+arm]
            delta=float(np.max(np.abs(score-ref)))
            assert delta<3e-5 and np.array_equal(score>=t,ref>=t)
            summary[arm]=dict(maximum_score_difference=delta,all_frozen_labels_reproduced=True,
                tp=int(np.sum((score>=t)&(y[test]==1))),fp=int(np.sum((score>=t)&(y[test]==0))))
    raw=native_locations(study,data)
    checked=0
    for d in sorted(set(day[test])):
        eligible=[i for i in np.flatnonzero(day==d) if str(keys[i]) in raw]
        assert eligible
        for j in np.unique(np.linspace(0,len(eligible)-1,min(5,len(eligible)),dtype=int)):
            ix=eligible[j]
            rc=np.load(raw[str(keys[ix])],allow_pickle=False)
            power=np.abs(fftshift(fft(rc.astype("c16"),axis=0,norm="ortho"),axes=0))**2
            assert np.array_equal(all_views[ix],prepare_input(rc,"rc-complex"))
            assert np.array_equal(all_views[ix],prepare_input(power,"rd-power"))
            checked+=1
    (HERE/"verification.json").write_text(json.dumps(dict(later_windows=int(test.sum()),models=summary,
         independently_recomputed_native_chips_in_both_input_forms=checked),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("study",type=Path)
    a=p.parse_args()
    main(a.data,a.study)
