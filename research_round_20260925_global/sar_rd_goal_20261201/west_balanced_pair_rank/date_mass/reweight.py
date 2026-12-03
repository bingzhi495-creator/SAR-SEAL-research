"""Repeat the registered pair loss using negative-sample-count scene weighting."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import run_pair as parent

unweighted_plans=parent.plans


def repeat_date_mass(base,coverage,geometry,labels,dates):
    weights,info=unweighted_plans(base,coverage,geometry,labels,dates)
    counts=[int(np.sum((dates==d)&(labels==-1))) for d in info]
    for name,pairs in weights.items():
        if pairs:
            weights[name]=[pair for pair,count in zip(pairs,counts,strict=True) for _ in range(count)]
    info["date_weighting"]={d:c/sum(counts) for d,c in zip(tuple(info),counts,strict=True)}
    info["supplemental_protocol_sha256"]=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()
    info["supplemental_source_sha256"]=sha256(Path(__file__).read_bytes()).hexdigest()
    return weights,info


def verify(data,project):
    with TemporaryDirectory(prefix="west_pair_date_weight_") as local:
        lock=Path(local)/"lock.json"
        result=Path(local)/"results.json"
        parent.lock_points(data,project,lock)
        parent.replay(data,project,lock,result)
        saved={}
        for f in (lock,result):
            assert f.read_bytes()==(HERE/f.name).read_bytes()
            saved[f.name]=sha256(f.read_bytes()).hexdigest()
        parent.save(HERE/"verification.json",dict(byte_exact=saved,formal_confirmation_scored=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("lock","replay","verify"))
    parser.add_argument("data",type=Path)
    parser.add_argument("project",type=Path)
    a=parser.parse_args()
    parent.plans=repeat_date_mass
    lock=HERE/"lock.json"
    if a.phase=="lock":
        parent.lock_points(a.data,a.project,lock)
    elif a.phase=="replay":
        parent.replay(a.data,a.project,lock,HERE/"results.json")
    else:
        verify(a.data,a.project)

