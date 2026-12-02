"""Offline re-evaluation on both expanded Finnish search domains after the two blind lists have been sealed."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import shapely
from shapely.geometry import Point
from shapely.ops import unary_union

from finland import epoch,load_day
from focused_fixed import eligible_facilities
from locked_association import bracket
from screen import HERE,read,write


def suppress(peaks):
    points=sorted(peaks,key=lambda p:(-p[1],*p[2:6]))
    if not points:return [],0
    tree=cKDTree(np.asarray([p[-2:] for p in points]))
    hidden=np.zeros(len(points),dtype=bool)
    kept=[];cross_group=0
    for i,v in enumerate(points):
        if hidden[i]:continue
        kept.append(v)
        for j in tree.query_ball_point(v[-2:],240):
            if j<=i or hidden[j]:continue
            hidden[j]=True;cross_group+=int(points[j][2]!=v[2])
    assert len(kept)+int(hidden.sum())==len(points)
    return kept,cross_group


def replay_groups(project,data,manifest,domains):
    sys.path.insert(0,str(HERE.parent/"finnish_independent_sea"))
    from blind import frozen_models, search_group
    prior,nets,thresholds=frozen_models(project,data)
    peaks={}
    for group,domain in sorted(domains.items()):
        module="finnish_independent_sea" if group==3 else "finnish_full_water"
        log=read(HERE.parent/module/f"grid_{group}.json")
        actual,n,local=search_group(group,log,data/module/"private",prior,nets)
        assert n==manifest["by_group"][str(group)]["cells"]
        assert actual.symmetric_difference(domain).area<.05
        peaks[group]=local
    return peaks,thresholds


def reference_inputs(domains,data):
    clocks,classes,_=load_day(data/HERE.name)
    turbines=eligible_facilities(data/HERE.name)
    trans=Transformer.from_crs(4326,3035,always_xy=True)
    q=lambda ll:np.asarray(trans.transform(*ll))
    facility=defaultdict(dict)
    locations={(clock,s):defaultdict(dict) for clock in clocks for s in (15,30)}
    for g,poly in domains.items():
        if poly.is_empty:continue
        signal=read(HERE.parent/("finnish_independent_sea/signal.json" if g==3 else f"finnish_full_water/signal_{g}.json"))
        t=(epoch(signal["first_utc"])+epoch(signal["last_utc"]))/2
        for k,(_,pt) in enumerate(turbines):
            xy=q([pt.x,pt.y])
            if poly.covers(Point(xy)):facility[k][g]=xy
        for clock,series in clocks.items():
            for win in (15,30):
                for ident,ll in bracket(series,t,win).items():
                    xy=q(ll)
                    if poly.covers(Point(xy)):locations[clock,win][ident][g]=xy
    return locations,classes,facility


def trim(ref,groups):
    return {ident:{g:p for g,p in seq.items() if g in groups} for ident,seq in ref.items() if any(g in groups for g in seq)}


def associations(rows,ref,radius):
    """Select the largest same-group one-to-one matching; choose minimum total distance among ties."""
    if not len(rows) or not ref:return 0,set(),[],set()
    neighbors={}
    for i,obs in enumerate(ref.values()):
        for group,location in obs.items():
            ix=np.flatnonzero(rows[:,0]==group)
            d=np.linalg.norm(rows[ix,2:]-location,axis=1)
            for idx,dist in zip(ix[d<=radius],d[d<=radius]):
                neighbors[i,int(idx)]=float(dist)
    if not neighbors:return 0,set(),[],set()
    ids=sorted({idx for i,idx in neighbors});indexes={idx:j for j,idx in enumerate(ids)}
    n=len(ref);m=len(ids);penalty=(n+1)*radius
    mat=np.full((n,m+n),2*penalty,dtype=float);mat[:,m:]=penalty
    for (i,idx),d in neighbors.items():mat[i,indexes[idx]]=d
    rr,cc=linear_sum_assignment(mat);ok=cc<m
    distances=mat[rr[ok],cc[ok]]
    count=int(np.count_nonzero(ok))
    assert count==sum(maximum_bipartite_matching(csr_matrix(mat[:,:m]<=radius),perm_type="column")>=0)
    return count,set(ids),distances.tolist(),{ids[j] for j in cc[ok]}


def run(project,data):
    module=HERE.parent/"finnish_full_water"
    private=data/module.name/"private"
    blind=read(module/"blind.json")
    assert blind["scored_without_reference"]
    domains={}
    for g,d in blind["by_group"].items():
        raw=(private/f"domain_{g}.wkb").read_bytes()
        assert sha256(raw).hexdigest()==d["domain_sha256"]
        domains[int(g)]=shapely.from_wkb(raw)
    for scope,d in blind["cohorts"].items():
        assert sha256((private/f"blind_{scope}.npz").read_bytes()).hexdigest()==d["blind_sha256"]
    peaks,thresholds=replay_groups(project,data,blind,domains)
    ref,classes,fac=reference_inputs(domains,data)
    official=read(module/"results.json")
    assert official["whole_sea_precision"] is None
    output={};metric_checks=0
    for scope,manifest in blind["cohorts"].items():
        groups=set(manifest["groups"])
        target=official["cohorts"][scope]
        poly=unary_union([domains[g] for g in groups])
        km=poly.area/1e6;caps=[int(km//v) for v in (100,20)]
        assert abs(km-manifest["area_km2"])<1e-7 and caps==manifest["caps"]
        fixed=trim(fac,groups)
        summary={};per_arm={};primary={}
        with np.load(private/f"blind_{scope}.npz") as files:
            expected_keys=set()
            for arm,cuts in thresholds.items():
                rows=[r for g in groups for r in peaks[g].get(arm,[])]
                ranked,overlap=suppress(rows)
                published=manifest["reports"][arm]
                assert len(ranked)==published["after_nms"] and len(rows)==published["local_peaks"]
                settings={"low":ranked[:caps[0]],"medium":ranked[:caps[1]]}
                settings.update({name:[r for r in ranked if r[1]>=t] for name,t in cuts.items() if t is not None})
                for set_name,selected in settings.items():
                    key=arm+"__"+set_name;expected_keys.add(key)
                    a=np.asarray([(r[2],r[1],*r[-2:]) for r in selected]).reshape(-1,4)
                    assert np.array_equal(a,files[key]) and len(a)==published["detected"][set_name]
                per_arm[arm]=dict(unpooled_maxima=len(rows),remaining_after_global_240m=len(ranked),
                                   rejected_by_first_suppressor_in_different_burst=overlap)
            assert set(files.files)==expected_keys
            for (clock,window),all_refs in ref.items():
                tag=clock+"_"+str(window)
                contacts=trim(all_refs,groups);civ={k:v for k,v in contacts.items() if k in classes}
                dy=dict(unique_broadcast_keys=len(contacts),five_type_keys=len(civ),civilian_distribution=dict(Counter(classes[k] for k in civ)),
                        fixed_sites=len(fixed),broadcast_burst_contacts=sum(map(len,contacts.values())),
                        facility_burst_contacts=sum(map(len,fixed.values())))
                assert dy==target["summary"][tag]
                summary[tag]=dy
                for key in files.files:
                    rows=files[key]
                    for official_result in target["results"][tag][key]["radii"]:
                        r=official_result["radius_m"]
                        count,near,distances,_=associations(rows,contacts,r)
                        ci,cn,_,ca=associations(rows,civ,r)
                        fi,fn,_,fa=associations(rows,fixed,r)
                        bc=len(near&fn);neither=len(rows)-len(near|fn)
                        for label,val in (("broadcast_matches",count),("five_type_matches",ci),("facility_matches",fi),
                                          ("near_both_categories",bc),("near_neither_known_category",neither),
                                          ("unmatched_to_any_broadcast",len(rows)-count)):
                            assert official_result[label]==val,(scope,tag,key,r,label)
                        median=official_result["median_broadcast_separation_m"]
                        assert (not distances and median is None) or (len(distances) and abs(np.median(distances)-median)<1e-6)
                        metric_checks+=1
                        if tag=="receiver_30" and r==240:
                            primary[key]=dict(alarms=len(rows),broadcast_matches=count,civilian_matches=ci,facility_matches=fi,
                                             potentially_near_both_broadcast_and_facility=bc,
                                             potentially_near_both_civilian_and_facility=len(cn&fn),
                                             assigned_same_alarm_civilian_and_facility=len(ca&fa),near_neither=neither)
        output[scope]=dict(groups=len(groups),unique_area_km2=km,
             duplicate_exposure_removed_km2=sum(domains[g].area for g in groups)/1e6-km,
             area_based_alarm_caps=caps,global_suppression=per_arm,reference=summary,
             primary_clock_240m=primary)
    return dict(verification="independently checked global suppression, two union areas, unique cross-burst references and all reported matching counts",
                original_blind_commitments_verified=True,score_source="Original frozen networks/local maxima. Global scoring order, 240m suppression, all temporal interpolation, cross-burst identity and matching recomputed independently.",
                number_of_scope_clock_rule_radius_checks=metric_checks,cohorts=output,
                whole_sea_precision=None,true_false_alarm_rate=None)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();write(HERE/"full_verification.json",run(a.project,a.data))

