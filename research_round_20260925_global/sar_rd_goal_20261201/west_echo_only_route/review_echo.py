"""Compare echo-only and paired footprints with the existing benchmark."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

from reconstruct import DAYS, HERE, read, save

sys.path.insert(0,str(HERE.parent/"west_selective_focus_route"))
import study as prior_route
from route import Footprint, area_prefix, first_covered, group_ends, plans, verify_prefix


CAPS=(100,250,500,1000)
EARLY = HERE.parent/"paired_dense_teacher"/"thresholds.json"
ROUTE_CALIBRATION = HERE.parent/"july_echo_calibration"/"results.json"


def scope_mask(domains, shape):
    result=np.zeros(shape,bool)
    for (r,c),v in domains.items():
        hr,wc=v.shape
        result[r:r+hr,c:c+wc]=v
    assert result.sum()==sum(v.sum() for v in domains.values())
    return result


def bits(mask, loc):
    r,c=np.asarray(loc,dtype=int).reshape(-1,2).T
    assert (r>=0).all() and (c>=0).all() and (r<mask.shape[0]).all() and (c<mask.shape[1]).all()
    return mask[r,c]


def reference_positions(day):
    from grid import common
    from score_ground import reference_by_product
    from shapely.prepared import prep
    from affine import Affine

    obs,feature,water,_,grid,_,forward,inverse=common(day)
    product=feature["properties"]["product"]
    catalogue=reference_by_product(obs/"source.csv",{product:prep(water)})[product]
    a,b,c=np.array([p for _,p in catalogue]).T
    lon,lat=np.rad2deg([np.arctan2(b,a),np.arctan2(c,np.hypot(a,b))])
    aff=grid*Affine.scale(2)
    coords=np.floor(np.column_stack((~aff)*forward.transform(lon,lat))).astype(int)[:,::-1]
    return catalogue,coords,aff,inverse


def candidate_overlap(old,new,cut):
    original={(int(r),int(c)):s for s,r,c in old}
    restored={(int(r),int(c)):s for s,r,c in new}
    common=set(original)&set(restored)
    old_locked={p for p,v in original.items() if v>=cut}
    new_locked={p for p,v in restored.items() if v>=cut}
    delta=np.array([abs(original[p]-restored[p]) for p in common])
    near=cKDTree(new[:,1:]).query(old[:,1:])[0]
    return dict(common_coordinates=len(common),identical_common_score=int((delta==0).sum()),
                common_score_max=float(delta.max(initial=0)),old_locked=len(old_locked),
                echo_locked=len(new_locked),common_locked=len(old_locked&new_locked),
                old_with_echo_candidate_within_one_cell=int((near<=1).sum()))


def route_echo(proposals, mask, focus, refs, aff, inv, lock, scorer, paired_cells, shared_ships, center_cut):
    name,s,rect=next(plans(proposals))
    assert name=="window10"
    padded=np.pad(mask,10)
    fp=Footprint(padded,(-10,-10),rect)
    checked=min(20,len(rect))
    verify_prefix(fp,rect,checked)
    center, halos=prior_route.spatial_support(refs,aff,inv,padded,np.array([-10,-10]))
    cr=fp.rank_at(center)
    hr=np.array([first_covered(fp.rank_at(h)) for h in halos])
    fi=fp.rank_at(focus[:,1:])
    area_count=int(mask.sum())
    groups=group_ends(s)
    prefixes={str(i):area_prefix(fp.water,groups,area_count*i//10000) for i in CAPS}
    prefixes["paired_area250"]=area_prefix(fp.water,groups,paired_cells)
    prefixes["july_center_lock"]=int(np.searchsorted(-s,-center_cut,side="right"))
    prefixes["july_rd_lock"]=int(np.searchsorted(-s,-lock,side="right"))
    routes={}
    score_rows={}
    for tag,n in prefixes.items():
        in_focus=(fi>0)&(fi<=n)
        desc=prior_route.route_exposure(n,fp,cr,hr)
        desc["shared_reference_centers"] = int(np.count_nonzero(shared_ships & (cr>0) & (cr<=n)))
        desc["added_reference_centers"] = int(desc["center_hits"]-desc["shared_reference_centers"])
        desc["available_paired_focus_peaks"]=int(in_focus.sum())
        routes[tag]=desc
        score_rows[tag]=scorer.mark(focus[in_focus],refs,aff,inv)
        assert sum(x=="tp" for _,x in score_rows[tag])<=desc["radius_upper"]
    return routes,score_rows,(s,fp.water,fp.nominal,{"centers":cr,"radius":hr})


def reference_set(table,flags):
    return [q for q,good in zip(table,flags) if good]


def day_results(day,data,locks,center_cut):
    from context import masks
    scorer=prior_route.SCORE
    catalogue,loc,aff,inv=reference_positions(day)
    comparison,old_aff,_=scorer.reference_sets(day,data)
    previous_route=read(HERE.parent/"west_selective_focus_route"/f"scores_{day}.json")
    assert old_aff==aff
    cache=data/HERE.name/f"{day}_echo.npz"
    out={}
    tallies={}
    for scope in ("full","sub"):
        with np.load(cache,allow_pickle=False) as artifact:
            valid,echo=artifact[f"{scope}_mask"],artifact[scope]
        pair=scope_mask(masks(data,day,scope),valid.shape)
        assert not (pair&~valid).any()
        old_scope="full_supported" if scope=="full" else "external_supported"
        old_refs,old_area=comparison[old_scope]
        paired=bits(pair,loc)
        assert Counter((k,tuple(p)) for k,p in old_refs)==Counter(
            (k,tuple(p)) for k,p in reference_set(catalogue,paired))
        suffix="" if scope=="full" else "_sub"
        with np.load(data/"paired_dense_teacher"/f"{day}{suffix}_calls.npz",allow_pickle=False) as previous:
            old,focus=previous["ordinary"],previous["focused_teacher"]
        assert bits(pair,old[:,1:]).all() and bits(pair,focus[:,1:]).all()
        a=float(valid.sum())*.0004
        available=bits(valid,loc)
        new_refs=reference_set(catalogue,available)
        metrics={
            "paired":scorer.mark(old,old_refs,aff,inv),
            "echo":scorer.mark(echo,new_refs,aff,inv),
            "echo_common_domain":scorer.mark(echo[bits(pair,echo[:,1:])],old_refs,aff,inv)
        }
        rd_lock=locks["ordinary"]["cal_recall80"]
        old_water=previous_route[scope]["cases"]["window10"]["250"]["valid_cells"]
        shared_ships=np.array([before for (k,_),after,before in zip(catalogue,available,paired)
                               if after and k=="ship"],bool)
        control,routed,frontier=route_echo(echo,valid,focus,new_refs,aff,inv,rd_lock,scorer,old_water,shared_ships,center_cut)
        metrics.update({"focus_route_"+k:v for k,v in routed.items()})
        old_n=sum(k=="ship" for k,_ in old_refs)
        n=sum(k=="ship" for k,_ in new_refs)
        cohorts={k:(old_n,old_area) if k in ("paired","echo_common_domain") else (n,a) for k in metrics}
        details={}
        for k,rows in metrics.items():
            label="focused_teacher" if k.startswith("focus_route_") else "ordinary"
            details[k]=scorer.summaries(rows,*cohorts[k],locks[label])
        raw=Counter(k for k,_ in new_refs)
        prior=Counter(k for k,_ in old_refs)
        out[scope]=dict(paired_area_km2=old_area,echo_area_km2=a,added_cells=int(valid.sum()-pair.sum()),
                        reference_roles=raw,prior_roles=prior,added_reference_roles=raw-prior,
                        overlap=candidate_overlap(old,echo,rd_lock),route=control,metrics=details)
        tallies[scope]=cohorts,metrics,frontier
        print(day,scope,a,raw,details["echo"]["locked"]["cal_recall80"],flush=True)
    return out,tallies


def aggregate(all_rows, all_series, locks):
    scorer=prior_route.SCORE
    total=defaultdict(lambda:[0,0.])
    rows=defaultdict(list)
    for cohorts,tallies,_ in all_rows:
        for key,(n,a) in cohorts.items():
            total[key][0]+=n
            total[key][1]+=a
            rows[key].extend(tallies[key])
    out={}
    for key, hit_records in rows.items():
        score_type="focused_teacher" if key.startswith("focus_route_") else "ordinary"
        out[key]=scorer.summaries(sorted(hit_records,key=lambda row:-row[0]),*total[key],locks[score_type])
    routes={}
    for tag in all_series[0]["route"]:
        routes[tag]=dict(prior_route.sum_counters(v["route"][tag] for v in all_series))
    roles=Counter()
    added=Counter()
    for item in all_series:
        roles.update(item["reference_roles"])
        added.update(item["added_reference_roles"])
    target=(4*total["echo"][0]+4)//5
    minimum={k:prior_route.same_threshold([item[2] for item in all_rows],target,k)
             for k in ("centers","radius")}
    return dict(target_ships=target,minimum_ranked_route=minimum,echo_area_km2=total["echo"][1],paired_area_km2=total["paired"][1],
                added_cells=int(sum(v["added_cells"] for v in all_series)),ships=total["echo"][0],
                reference_roles=roles,added_reference_roles=added,route=routes,metrics=out)


def run(data,project):
    prior_route.setup(project)
    digest=hashlib.sha256(EARLY.read_bytes()).hexdigest()
    locks=read(EARLY)["locks"]
    route_hash=hashlib.sha256(ROUTE_CALIBRATION.read_bytes()).hexdigest()
    center_cut=read(ROUTE_CALIBRATION)["center_route_cut"]
    assert isinstance(center_cut,(int,float)) and np.isfinite(center_cut)
    results={}
    by_domain=defaultdict(list)
    for day in DAYS:
        results[day],values=day_results(day,data,locks,center_cut)
        for scope,item in values.items():
            by_domain[scope].append(item)
    report={}
    prior=read(EARLY.parent/"pooled.json")
    for scope,items in by_domain.items():
        baseline_key="full_supported" if scope=="full" else "external_supported"
        row=aggregate(items,[results[d][scope] for d in DAYS],locks)
        assert row["metrics"]["paired"]==prior[baseline_key]["models"]["ordinary"]
        report[scope]=row
    assert digest==hashlib.sha256(EARLY.read_bytes()).hexdigest()
    assert route_hash==hashlib.sha256(ROUTE_CALIBRATION.read_bytes()).hexdigest()
    save("results.json",dict(july_lock_sha256=digest,center_calibration_sha256=route_hash,
                             center_route_cut=center_cut,pooled=report,by_day=results))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    a=p.parse_args()
    run(a.data,a.project)
