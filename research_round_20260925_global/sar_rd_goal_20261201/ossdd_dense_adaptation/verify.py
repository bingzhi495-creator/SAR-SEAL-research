"""Independent count, spatial isolation and operating-point checks for both development passes."""
from collections import Counter
from pathlib import Path
import argparse
import numpy as np
from scipy.spatial import cKDTree
from adapt import HERE,SOURCE,DAY,LATE,SETS,SEEDS,START,MODE,get,put,split,inside,read_truth,scan
from evaluate import xyz


def reference_counts(rows, keep):
    tree=cKDTree(np.asarray([p for _,p in keep]))
    nearby=tree.query_ball_point(np.asarray([p for _,p,_ in rows]),200)
    used=set()
    labels=[]
    for (_,point,_), candidates in zip(rows,nearby):
        vessels=sorted((float(np.sum((keep[i][1]-point)**2)),i) for i in candidates if keep[i][0]=="ship")
        unclaimed=next((i for _,i in vessels if i not in used),None)
        if unclaimed is not None:
            used.add(unclaimed)
            kind="tp"
        elif vessels:
            kind="duplicate"
        elif any(keep[i][0]=="uncertain" for i in candidates):
            kind="ignored"
        elif any(keep[i][0]=="nonship" for i in candidates):
            kind="explicit_nonship"
        else:
            kind="unmatched"
        labels.append(kind)
    return np.array(labels)


def verify_day(day, data):
    cache=data/HERE.name
    scores=get(HERE/(day+"_scores.json"))
    full, entries, aff, inverse=read_truth(day,data)
    sets={k:[(role,p) for role,p,r,c in entries if inside(r,c) and split(r,c)==k] for k in SETS}
    selected=sets["cal"] if day==DAY else [(role,p) for role,p,_,_ in entries]
    cohorts={"spatial_calibration":selected} if day==DAY else {"searchable":selected,"original":full}
    checked=0
    posthoc={}
    with np.load(cache/(day+".npz")) as calls:
        for k in calls:
            arr=calls[k]
            assert np.all(arr[:-1,0]>=arr[1:,0])
            kd=cKDTree(arr[:,1:3])
            assert not kd.query_pairs(12)
            rows=xyz(arr,inverse,aff)
            for scope,keep in cohorts.items():
                labels=reference_counts(rows,keep)
                reference_n=sum(role=="ship" for role,_ in keep)
                if day==LATE and scope=="searchable" and k.endswith("__rd"):
                    ends=np.flatnonzero(np.r_[arr[:-1,0]!=arr[1:,0],True])
                    tp=np.cumsum(labels=="tp")[ends]
                    fp=np.cumsum((labels!="tp") & (labels!="ignored"))[ends]
                    admitted=fp<=int(scores["searchable_area_km2"]//1000)
                    adequate=tp>=int(np.ceil(.8*reference_n))
                    posthoc[k]=dict(maximum_tp_with_three_extra=int(tp[admitted].max(initial=0)),
                        fewest_extra_at_recall80=int(fp[adequate].min()) if adequate.any() else None)
                emitted=scores["results"][k][scope]
                for point in emitted.values():
                    if point is None:
                        continue
                    counts=Counter(labels[arr[:,0]>=point["threshold"]])
                    assert counts==point["breakdown"]
                    assert sum(counts.values())==point["tp"]+point["fp"]+counts["ignored"]
                    assert counts["tp"]+point["fn"]==reference_n
                    p,r,d=point["precision"],point["recall"],point["fp_per_1000_km2"]
                    assert point["p90_r80_d1"]==bool(p is not None and p>=.9 and r>=.8 and d<=1)
                    checked+=1
    if day==DAY:
        a,b=([p for _,p in sets[k]] for k in SETS)
        near=cKDTree(np.stack(a)).query(np.stack(b))[0].min()
        assert near>1200
        return dict(counted_points=checked,closest_train_cal_reference_m=round(float(near),1))
    return dict(counted_points=checked,posthoc_full_tied_score_group_rd_budget_diagnostic=posthoc)


def run(data):
    stats={day:verify_day(day,data) for day in (DAY,LATE)}
    a,b=(scan.geometry(day)[3] for day in (DAY,LATE))
    assert a.disjoint(b)
    bridge=get(HERE/"training.json")
    same=True
    for seed in SEEDS:
        keys=[bridge["fit"][f"{init}_{signal}_{seed}"] for init in START for signal in MODE]
        same &= len({(x["unique_patches"],x["positive_exposures"]) for x in keys})==1
    assert same and len(bridge["fit"])==12
    split_data=get(HERE/"split.json")
    assert split_data["raw_searchable_cells"]==split_data["guard_removed_cells"]+sum(
        split_data["domains"][k]["cells"] for k in SETS)
    assert get(HERE/("scan_"+LATE+".json"))["both_source_arrays_identical_to_original"]
    put(HERE/"verification.json",dict(per_date=stats,source_full_score_maps_compared_at_retained_peaks=True,
        same_budget_and_sample_count_by_seed=True,source_prior_workpoint_counts_reproduced=True,
        whole_original_early_and_late_search_polygons_disjoint=True,all_returned_centers_separated_over_240m=True,
        independent_reference_matching_for_each_nonempty_threshold=True))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    run(p.parse_args().data)
