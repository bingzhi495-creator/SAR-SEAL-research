"""Replay a July-only cross-polar spatial contrast on real echo windows."""
import argparse
from pathlib import Path

import numpy as np

from polar_maps import HERE, patches, summarize
from shape_stage import calibrate, evaluate

ARMS=("brightness","true_overlap","opposite_overlap","random_radial_overlap","noncoherent_overlap")


def measure(day,entry):
    rd,_,_,_,_,physical,support,_,_,_=entry
    z,ok,info=patches(day,rd,support,physical,summarize=summarize,feature_shape=(13,))
    assert not (ok&~support).any()
    if ok.any():
        info["real_spatial_medians"]=np.median(z[ok,1:4],axis=0).tolist()
        info["opposite_spatial_medians"]=np.median(z[ok,4:7],axis=0).tolist()
        info["opposite_changes_spatial_vector"]=int(np.any(z[ok,1:4]!=z[ok,4:7],axis=1).sum())
    return entry,z,ok,info


def design(rd,contrast,z,i,ok):
    extra=z[ok,1+3*(i-1):1+3*i] if i else np.zeros((int(ok.sum()),3))
    return np.column_stack((rd[ok,0],contrast[ok],z[ok,0],extra))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("calibrate","evaluate"))
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    a=p.parse_args()
    (calibrate if a.stage=="calibrate" else evaluate)(a.data,a.project,directory=HERE,
                                                      arms=ARMS,measure=measure,design=design)
