"""Verify exact scope and second implementation of the bounded weak-tail heads."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.special import expit

from suppression import ARMS, HERE, model


def raw_delta(x, w, arm, seed):
    p = f"{arm}_{seed}_layer"
    h = np.stack([np.tanh(np.sum(x*coefficient,axis=1)+bias)
                  for coefficient,bias in zip(w[p+"0_weight"],w[p+"0_bias"],strict=True)],axis=1)
    return model.MAX_PENALTY*expit(np.sum(h*w[p+"1_weight"],axis=1)+w[p+"1_bias"][0])


def check(data):
    records = {}
    cache = data/HERE.name
    total = 0
    err = 0.
    with np.load(cache/"weights.npz",allow_pickle=False) as w:
        for day in (*model.prior.EARLY,*model.prior.LATER):
            records[day] = {}
            source = data/model.prior.prior.HERE.name/f"{day}_features.npz"
            with np.load(source,allow_pickle=False) as x:
                for scope,end in (("full",""),) if day in model.prior.EARLY else (("full",""),("sub","_sub")):
                    with np.load(cache/f"{day}{end}_calls.npz",allow_pickle=False) as z:
                        base=z["ordinary"]
                        np.testing.assert_array_equal(base, model.original(day,data,scope))
                        pos = np.lexsort((base[:,2],base[:,1]))
                        raw=np.column_stack((base[:,0],x[scope+"_features"][:,:24])).astype("f4")
                        values=np.clip((raw.astype("f8")-w["center"])/w["scale"],-5,5)
                        for arm in ARMS:
                            signed=z[arm]
                            order=np.lexsort((signed[:,2],signed[:,1]))
                            np.testing.assert_array_equal(signed[order,1:],base[pos,1:])
                            observed=base[pos,0]-signed[order,0]
                            assert np.all(observed>=0) and np.all(observed <= model.MAX_PENALTY + 1e-7)
                            expected=np.mean([raw_delta(values,w,arm,k) for k in model.SEEDS],axis=0)
                            err=max(err,float(np.max(abs(observed-expected[pos]))))
                            total+=len(observed)
                        records[day][scope]=len(base)
    assert err < 1.e-6
    model.prior.HERE=HERE
    model.prior.put("verification.json",dict(independently_recomputed_scores=total,
        largest_absolute_difference=err, full_candidate_banks_unchanged=True,
        complete_records=records, old_locks_sha256=hashlib.sha256((HERE/"thresholds.json").read_bytes()).hexdigest()))
    print(total,err,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    check(cli.parse_args().data)

