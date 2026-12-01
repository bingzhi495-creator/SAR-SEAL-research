"""Recreate physical paired power before augmenting; verify source window labels, ranks and order."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"paired_semantic_space"))
import fit
sys.path.insert(0,str(fit.ROOT/"gfw_candidate_transfer"))
import target


def main(data):
    cache = data/HERE.name/"linear"
    cache.mkdir(parents=True,exist_ok=True)
    dates = target.early()
    assert set(dates)==set(fit.TRAIN)
    out = {}
    for day in fit.TRAIN:
        # The original gather only applies ranks at write time. Intercept that final transform.
        with patch.object(target,"LOCAL",cache), patch.object(target,"ranks",lambda v:v):
            target.gather(day,*dates[day])
        with np.load(cache/(day+".npz")) as power,np.load(fit.ROOT/"gfw_candidate_transfer"/"private"/(day+".npz")) as ranked:
            checks = {}
            for k in ("focused","rd"):
                p = power[k]
                assert (p>0).all() and np.isfinite(p).all()
                assert np.array_equal(target.ranks(p),ranked[k])
                checks[k]=int(p.size)
            for k in ("y","base"):
                assert np.array_equal(power[k],ranked[k])
            y = power["y"]
            out[day] = dict(ships=int(y.sum()),nonships=int((y==0).sum()),exact_natural_rank_values=checks)
    fit.save(HERE/"admission.json",out)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    main(p.parse_args().data)
