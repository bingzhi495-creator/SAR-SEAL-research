"""Independently match fixed sites and recompute annulus scores and exact allowance."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import expit

from study import ARMS, HERE, model, matrix


def signed(x,params,arm,seed):
    root=f"{arm}_{seed}_layer"
    hidden=np.stack([np.tanh(np.sum(x*w,axis=1)+b)
        for w,b in zip(params[root+"0_weight"],params[root+"0_bias"],strict=True)],axis=1)
    return model.MAX_PENALTY*expit(np.sum(hidden*params[root+"1_weight"],axis=1)+params[root+"1_bias"][0])


def check(data,folder):
    cache=data/folder.name
    model.prior.HERE=folder
    model.SCORE.scan.geolibs()
    case = {}
    audited=unchanged=0
    maximum=0.
    old_cut=model.prior.get(folder/"common_cutoff.json")["old_cutoff"]
    greater={"full_supported":{},"external_supported":{}}
    with np.load(cache/"weights.npz",allow_pickle=False) as q:
        for day in (*model.prior.EARLY,*model.prior.LATER):
            case[day]={}
            maps=model.SCORE.reference_sets(day,data) if day in model.prior.LATER else None
            with np.load(cache/f"{day}_features.npz",allow_pickle=False) as f:
                for scope,end in (("full",""),) if maps is None else (("full",""),("sub","_sub")):
                    with np.load(cache/f"{day}{end}_calls.npz",allow_pickle=False) as z:
                        base=z["ordinary"]
                        np.testing.assert_array_equal(base,model.original(day,data,scope))
                        np.testing.assert_array_equal(base,f[scope+"_calls"])
                        ix=np.lexsort((base[:,2],base[:,1]))
                        features=f[scope+"_features"]
                        mask=f[scope+"_measured"]
                        assert np.array_equal(features[:,0,:2],features[:,1,:2])
                        assert np.array_equal(features[:,0,:2],features[:,2,:2])
                        case[day][scope]=dict(rows=len(base),coverage=int(mask.sum()))
                        for arm in ARMS:
                            ranked=z[arm]
                            order=np.lexsort((ranked[:,2],ranked[:,1]))
                            np.testing.assert_array_equal(ranked[order,1:],base[ix,1:])
                            got=base[ix,0]-ranked[order,0]
                            v=matrix(base[:,0],features,arm).astype("f8")
                            standardized=np.clip((v-q[arm+"_center"])/q[arm+"_scale"],-5,5)
                            expected=np.mean([signed(standardized,q,arm,seed) for seed in model.SEEDS],axis=0)
                            use=mask[ix]
                            maximum=max(maximum,float(np.max(abs(got[use]-expected[ix][use]))))
                            assert np.all(got>=0) and not np.any(got[~use])
                            audited+=int(use.sum())
                            unchanged+=int((~use).sum())
                        if maps is not None:
                            refsets,aff,inv=maps
                            domain="full_supported" if scope=="full" else "external_supported"
                            refs,_=refsets[domain]
                            for arm in z.files:
                                rows=model.SCORE.mark(z[arm],refs,aff,inv)
                                count=Counter(k for s,k in rows if s>=old_cut)
                                greater[domain].setdefault(arm,Counter()).update(count)
    for domain, arms in greater.items():
        ref=model.prior.get(folder/"common_cutoff.json")["results"][domain]
        for arm, counts in arms.items():
            assert counts==Counter(ref[arm]["breakdown"])
    assert maximum<1e-6
    model.prior.put("verification.json",dict(recomputed_candidate_scores=audited,identical_unsupported=unchanged,
        score_max_difference=maximum, exact_common_threshold_count_recomputed=True, cases=case))
    print(audited,unchanged,maximum,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--relaxed",action="store_true")
    args=parser.parse_args()
    check(args.data,HERE.parent/"west_relaxed_joint_tail" if args.relaxed else HERE)


