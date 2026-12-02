"""Use the standard locked candidate calibration and fixed known-object comparisons."""

import argparse
import importlib.util
from pathlib import Path
import sys

from extract import ARMS, HERE

LIB=HERE.parent


def load(path,alias):
    spec=importlib.util.spec_from_file_location(alias,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(stage,data):
    if stage in ("calibrate","evaluate"):
        shared=load(LIB/"west_nested_rd_rerank"/"rank.py","rf_interaction_model")
        shared.run(stage,data,HERE,ARMS,"joint")
    else:
        sys.path.insert(0,str(LIB/"west_range_doppler_joint"))
        shared=load(LIB/"west_range_doppler_joint"/"compare_locked.py","rf_interaction_fixed")
        shared.run(data,HERE)
        sys.path.insert(0,str(LIB/"west_copolar_phase_contrast"))
        pairs=load(LIB/"west_copolar_phase_contrast"/"experiment.py","rf_interaction_pairs")
        pairs.HERE, pairs.ARMS = HERE, ARMS
        pairs.conditional(data)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("calibrate","evaluate","conditional"))
    parser.add_argument("data",type=Path)
    args=parser.parse_args()
    run(args.stage,args.data)


