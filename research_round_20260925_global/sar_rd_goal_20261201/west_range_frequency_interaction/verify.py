"""Check that independent and shifted controls share marginals and fixed candidates."""

import argparse
from pathlib import Path

import numpy as np

from extract import ARMS, HERE, model
from study import load, LIB


def verify(data):
    estimator=load(LIB/"west_nested_rd_rerank"/"verify.py","independent_rf_math").estimate
    cache=data/HERE.name
    old=model.prior.get(HERE/"common_cutoff.json")["old_cutoff"]
    all_checked=fallback=0
    worst=0.
    scopes_by_day={}
    with np.load(cache/"weights.npz",allow_pickle=False) as weights:
        for day in (*model.prior.EARLY,*model.prior.LATER):
            early=day in model.prior.EARLY
            scopes_by_day[day]={}
            for scope,end in (("full",""),) if early else (("full",""),("sub","_sub")):
                base=model.original(day,data,scope)
                with np.load(cache/f"{day}{end}_calls.npz",allow_pickle=False) as z:
                    np.testing.assert_array_equal(base,z["ordinary"])
                    if day=="20200719":
                        for arm in z.files:
                            if arm=="ordinary":
                                continue
                            np.testing.assert_array_equal(base,z[arm])
                            fallback+=len(base)
                        continue
                    with np.load(cache/f"{day}_features.npz",allow_pickle=False) as y:
                        np.testing.assert_array_equal(base,y[scope+"_calls"])
                        arrays=y[scope+"_features"]
                        support=y[scope+"_measured"]
                        nominal=y[scope+"_nominal"]
                    np.testing.assert_array_equal(arrays[:,0,:2],arrays[:,1,:2])
                    np.testing.assert_array_equal(arrays[:,0,:2],arrays[:,2,:2])
                    idx=np.lexsort((base[:,2],base[:,1]))
                    for arm in z.files:
                        if arm=="ordinary":
                            continue
                        order=np.lexsort((z[arm][:,2],z[arm][:,1]))
                        np.testing.assert_array_equal(z[arm][order,1:],base[idx,1:])
                        diff=base[idx,0]-z[arm][order,0]
                        method=arm.removesuffix("_nominal")
                        use=(nominal if arm.endswith("_nominal") else support)[idx]
                        if method=="scalar":
                            f=np.zeros((int(use.sum()),4))
                        else:
                            f=arrays[idx[use],ARMS.index(method)]
                        x=np.column_stack((base[idx[use],0],f)).astype("f4").astype("f8")
                        known=np.mean([estimator(x,weights,method,seed) for seed in model.SEEDS],axis=0)
                        assert np.all(diff>=0) and np.all(diff[~use]==0)
                        worst=max(worst,float(np.max(abs(known-diff[use]))))
                        all_checked+=int(use.sum())
                        fallback+=int((~use).sum())
                    reported=base[:,0]>=old
                    scopes_by_day[day][scope]=dict(total=len(base),measured=int(support.sum()),
                        original_reported=int(reported.sum()),measured_original_reported=int((reported&support).sum()))
    assert worst<1e-6
    model.prior.HERE=HERE
    model.prior.put("verification.json",dict(original_sites_exact=True,
        identical_true_marginals_across_controls=True, audited_deductions=all_checked,
        exact_fallbacks=fallback, maximum_independent_scoring_difference=worst,
        fixed_threshold_observation_support=scopes_by_day))
    print(all_checked,fallback,worst,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    verify(parser.parse_args().data)

