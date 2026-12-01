"""Independently recompute sampled ring features and every locked aggregate in the released table."""
import argparse
from collections import Counter
from pathlib import Path
import hashlib
import numpy as np
from scipy.special import expit
from context import HERE,EARLY,LATE,bank,get,out
from fit import ARMS


def main(data):
    adm=get(HERE/"admission.json");tables=get(HERE/"results.json")
    assert hashlib.sha256((HERE/"thresholds.json").read_bytes()).hexdigest()==tables["threshold_sha256"]
    checks=Counter()
    yy,xx=np.mgrid[-60:61,-60:61]
    sq=xx*xx+yy*yy
    ideal=np.array([np.count_nonzero((sq>r*r)&(sq<=h*h)) for r,h in [(12,30),(30,60)]])
    for day in (*EARLY,*LATE):
        for scope,d in adm[day].items():
            calls=bank(data,day,scope)
            assert np.array_equal(ideal,d["ideal_ring_cells"])
            with np.load(data/HERE.name/f"{day}_{scope}_input.npz") as v:
                x=v["x"];ok=v["ok"]
                assert np.array_equal(ok,(x[:,1:3]>=.20).all(1))
                for i in np.linspace(0,len(x)-1,49,dtype=int):
                    delta=calls[:,1:]-calls[i,1:]
                    distances=(delta**2).sum(1)
                    for j,(r,h) in enumerate([(12,30),(30,60)]):
                        vals=calls[(distances>r*r)&(distances<=h*h),0]
                        count=int(round(x[i,1+j]*ideal[j]))
                        if len(vals):
                            computed=[len(vals)/(count*.0004),np.count_nonzero(vals>=d["bright_score_threshold"])/(count*.0004),
                                      expit(vals).mean(),expit(vals).max()]
                        else:computed=np.zeros(4)
                        assert np.allclose(computed,x[i,3+j*4:7+j*4],atol=1e-12,rtol=0)
                        checks["brute_response_ring_rows"]+=1
                rank=np.searchsorted(np.quantile(x[ok,0],[1/3,2/3]),x[:,0])
                support=np.searchsorted([.5,.8],x[:,1:3],side="right")
                for seed in (271,619):
                    perm=v[f"perm{seed}"]
                    assert np.array_equal(np.sort(perm),np.arange(len(perm)))
                    assert np.array_equal(rank,rank[perm]) and np.array_equal(support,support[perm]) and np.array_equal(ok,ok[perm])
                    checks["verified_shuffle_strata_and_permutation"]+=1
            if scope=="train":continue
            with np.load(data/HERE.name/f"{day}_{scope}_scores.npz") as v:
                sort=lambda rows:np.lexsort((rows[:,2],rows[:,1]))
                idx=sort(calls)
                for arm in ARMS:
                    a=v[arm];other=sort(a)
                    assert np.array_equal(calls[idx,1:],a[other,1:]) and np.array_equal(calls[idx,0][~ok[idx]],a[other,0][~ok[idx]])
                    checks["retained_candidate_records"]+=len(calls)
                    checks["unavailable_window_fallback_records"]+=int((~ok).sum())
    for scope,item in tables["pooled"].items():
        assert item["ships"]==sum(tables["reference"][d][scope]["reference_roles"]["ship"] for d in LATE)
        for arm,res in item["models"].items():
            for point,q in res["locked"].items():
                if q is None:continue
                counts=Counter()
                for day in LATE:
                    counts.update(tables["daily"][day][scope][arm]["locked"][point]["breakdown"])
                assert counts==q["breakdown"]
                checks["pooled_fixed_points_recounted"]+=1
    out("verification.json",dict(checks=checks,threshold_checksum_matches=True))
    print(dict(checks))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);main(p.parse_args().data)
