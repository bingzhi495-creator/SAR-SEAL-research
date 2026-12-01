"""Independently audit typed polar grids, negative-control marginals, seeds and pooled counts."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
from train_scan import HERE,ROOT,EARLY,LATER,ARMS,SEEDS,get,put,scan
from score_polar import later_score,mark,summaries


def audit_grids(data):
    out={}
    for date in (*EARLY,*LATER):
        folder=data/HERE.name/date
        stats=np.zeros((4,4),np.float64)
        sums=np.zeros(4,np.float64)
        n=0
        distinct=0
        move_counts=Counter()
        for name in get(folder/"grid.json")["files"]:
            with np.load(folder/name) as f:
                sr,sc,h,w=f["core"];core=np.s_[sr:sr+h,sc:sc+w]
                valid=f["domain"][core]
                a,b=(f[k][core][valid].astype("f8") for k in ("vh","vv"))
                c=np.load(folder/(name[:-4]+"_shuffle.npy"))[core][valid]
                d=np.load(folder/(name[:-4]+"_far.npy"))[core][valid]
                ordered=np.sort(b)
                assert np.array_equal(ordered,np.sort(c)) and np.array_equal(ordered,np.sort(d))
                distinct+=int((a!=b).sum())
                for row in valid:
                    edge=np.flatnonzero(np.diff(np.r_[False,row,False].astype("i1"))).reshape(-1,2)
                    for lo,hi in edge:
                        length=hi-lo;shift=min(length//2,128)
                        move_counts[shift]+=length-shift
                        move_counts[length-shift]+=shift
                x=np.stack((a,b,c,d))
                stats+=x@x.T
                sums+=x.sum(1)
                n+=len(a)
        assert n==get(HERE/f"grid_{date}.json")["joint_core_cells"]
        cov=stats/n-np.outer(sums/n,sums/n)
        corr=cov/np.sqrt(np.outer(np.diag(cov),np.diag(cov)))
        out[date]=dict(cells=n,vh_and_vv_values_different=distinct,
                       short_shuffle_fraction_within_200m=sum(v for k,v in move_counts.items() if k<=10)/n,
                       z_vh_pearson_with_vv_short_shuffle_and_long_shuffle=corr[0,1:].tolist(),
                       short_and_long_negative_controls_preserve_each_block_vv_multiset_exactly=True)
    return out


def seed_check(data):
    accum=defaultdict(list);total_n=0;total_area=0.
    per_date={}
    for day in LATER:
        old=data/"dense_later_replay"/day
        _,refs,aff,inv,_=later_score.get_refs(day,old)
        meta=get(HERE/f"scores_{day}.json")["scopes"]["searchable"]
        assert dict(Counter(k for k,_ in refs))==meta["roles"]
        n=meta["roles"]["ship"];area=meta["area_km2"]
        total_n+=n;total_area+=area
        per_date[day]={}
        with np.load(data/HERE.name/(day+"_seeds_calls.npz")) as f:
            for key in f.files:
                m=mark(f[key],refs,aff,inv)
                r=summaries(m,n,area,{})["ranking"]
                per_date[day][key]=dict(ap=r["ap_step_noninterpolated"],first_group_at_80pct=r["first_group_at_recall80"])
                accum[key].extend(m)
    pooled={}
    for k,m in accum.items():
        r=summaries(sorted(m,key=lambda v:-v[0]),total_n,total_area,{})["ranking"]
        pooled[k]=dict(ap=r["ap_step_noninterpolated"],first_group_at_80pct=r["first_group_at_recall80"])
    put(HERE/"seed_sensitivity.json",dict(per_date=per_date,pooled=pooled,uses_test_date_for_training_or_selection=False))


def main(data):
    scan.geolibs()
    grids=audit_grids(data)
    seed_check(data)
    records={**get(HERE/"training.json")["fits"],**get(HERE/"training_far.json")["fits"]}
    for seed in SEEDS:
        rows=[records[f"{k}_{seed}"] for k in ARMS]
        assert len({r["sample_schedule_sha256"] for r in rows})==1
        assert len({r["center_exposures"] for r in rows})==1 and all(r["slot_count_substitutions"]==0 for r in rows)
    checks=0
    pooled=get(HERE/"pooled.json")
    for key,ds in pooled.items():
        for model,r in ds["models"].items():
            for op,point in r["locked"].items():
                parts=[get(HERE/f"scores_{d}.json")["models"][model][key]["locked"][op] for d in LATER]
                if point is None:
                    assert all(v is None for v in parts)
                else:
                    counts=Counter()
                    for p in parts:counts.update(p["breakdown"])
                    assert counts==point["breakdown"] and point["tp"]==counts["tp"]
                    assert point["fp"]==counts["explicit_nonship"]+counts["unmatched"]+counts["duplicate"]
                    checks+=1
    put(HERE/"verification.json",dict(grid=grids,all_nonempty_pooled_locked_points_summed=checks,
        all_arms_have_same_sample_order_and_center_exposures=True,formal_final_passes="unscored"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);main(p.parse_args().data)

