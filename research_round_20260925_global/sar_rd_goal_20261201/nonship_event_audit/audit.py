"""Resolve existing explicit-nonship alarms to source events on two development passes."""
from collections import Counter,defaultdict
import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from shapely.geometry import Point,shape
from shapely.prepared import prep

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_PUBLIC_RESEARCH_ROOT",str(HERE.parent)))
sys.path.insert(0,str(ROOT))
from historical_revisit.evaluate import History,admission,eligible,read,replay
from score_ground import geocode,reference_by_product,xyz
from build_source_event_map import collapse
from independent import history_flow,min_cover

DAYS=("20200724","20200719")
DISTANCES=("xView3_shoreline_distance_from_shore_km","global_shoreline_vector_distance_from_shore_km")
ROLES=("tp","explicit_nonship","duplicate","unmatched","ignored")


def census(path,scene,region):
    rows=defaultdict(list)
    with path.open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            if row["SLC_product_identifier"]==scene:
                rows[row["detect_id"]].append(row)
    named=[]
    for ident,group in rows.items():
        lat,lon=next(iter({(float(r["detect_lat"]),float(r["detect_lon"])) for r in group}))
        assert all(float(r["detect_lat"])==lat and float(r["detect_lon"])==lon for r in group)
        if not region.covers(Point(lon,lat)):
            continue
        obj,_=collapse(group)
        role="uncertain"
        if obj["confidence"] in ("MEDIUM","HIGH") and obj["is_vessel"] is not None:
            role="ship" if obj["is_vessel"] else "nonship"
        named.append(dict(key=ident,position=xyz(lat,lon),site=(lat,lon),role=role,
                          metadata={k:obj[k] for k in ("confidence","source",*DISTANCES)}))
    return named


def ambiguous_bounds(edges):
    """Fewest / most distinct admissible sites over all assign-one-per-alarm choices."""
    if not edges:return 0,0
    sites=sorted(set.union(*map(set,edges)))
    idx={s:i for i,s in enumerate(sites)}
    distinct=sorted(set(tuple(sorted(idx[s] for s in row)) for row in edges))
    cover=np.zeros((len(distinct),len(sites)))
    for i,row in enumerate(distinct):cover[i,list(row)]=1
    sol=milp(np.ones(len(sites)),integrality=np.ones(len(sites)),bounds=Bounds(0,1),
             constraints=LinearConstraint(csr_matrix(cover),1,np.inf))
    assert sol.success and (cover@np.rint(sol.x)>=1).all()
    graph=np.zeros((len(edges),len(sites)),dtype=bool)
    for i,row in enumerate(edges):graph[i,[idx[s] for s in row]]=True
    largest=int((maximum_bipartite_matching(csr_matrix(graph),perm_type="column")>=0).sum())
    assert min_cover(edges)==int(round(sol.fun))
    return int(round(sol.fun)),largest


def one_use_history(neighbors,min_dates):
    # A selected current site needs min_dates different dates. Each historical
    # event/date/location and each current site/date may contribute only once.
    candidates=[v for v in neighbors if len({day for day,site in v})>=min_dates]
    if not candidates:return 0
    links=[(i,point) for i,edge in enumerate(candidates) for point in sorted(edge)]
    m=len(candidates)
    n=m+len(links)
    rows=[]; lo=[]; hi=[]
    def constraint(coeff,left,right):
        line=np.zeros(n)
        for j,weight in coeff:line[j]=weight
        rows.append(line);lo.append(left);hi.append(right)
    by_site=defaultdict(list);by_old=defaultdict(list);by_date=defaultdict(list)
    for j,(i,point) in enumerate(links,start=m):
        by_site[i].append(j);by_old[point].append(j);by_date[i,point[0]].append(j)
    for i,js in by_site.items():constraint([(i,-min_dates)]+[(j,1) for j in js],0,0)
    for js in [*by_old.values(),*by_date.values()]:constraint([(j,1) for j in js],0,1)
    mat=csr_matrix(rows)
    c=np.r_[-np.ones(m),np.zeros(len(links))]
    opt=milp(c,integrality=np.ones(n),bounds=Bounds(0,1),constraints=LinearConstraint(mat,lo,hi))
    assert opt.success
    out=np.rint(opt.x)
    assert (mat@out>=lo).all() and (mat@out<=hi).all()
    if min_dates==1:
        _,maximum=ambiguous_bounds(candidates)
        assert maximum==int(out[:m].sum())
    assert int(out[:m].sum())==history_flow(candidates,min_dates)
    return int(out[:m].sum())


def context(sites,history):
    near_sets=[];distribution=Counter();guarded=Counter()
    for lat,lon in sites:
        near=history.tree.query_ball_point(xyz(lat,lon),200)
        old={(history.dates[j],tuple(history.tree.data[j])) for j in near if history.labels[j]=="nonship"}
        dates=len({i[0] for i in old})
        distribution[dates]+=1
        flags={history.labels[j] for j in near}
        if dates and ("ship" in flags or "unknown" in flags):
            guarded["any_ship_or_unknown"]+=1
            guarded["near_ship"]+=int("ship" in flags);guarded["near_unknown"]+=int("unknown" in flags)
        else:near_sets.append(old)
    valid_dates=[len({i[0] for i in old}) for old in near_sets]
    return dict(distinct_current_sites=len(sites),historical_nonship_dates_before_guard=dict(sorted(distribution.items())),
               protected_by_history=dict(guarded), after_guard_any_date=sum(d>=1 for d in valid_dates),
               after_guard_at_least_two_dates=sum(d>=2 for d in valid_dates),
               one_date_with_no_old_site_reuse=one_use_history(near_sets,1),
               two_dates_with_no_old_site_reuse=one_use_history(near_sets,2))


def shore(km):
    if km is None or not np.isfinite(km) or km<0:return "unknown"
    if km<=2:return "0_to_2_km"
    return "over_2_to_10_km" if km<=10 else "over_10_km"


def profile(sites,metadata):
    ans={}
    for field in ("source","confidence",*DISTANCES):
        count=Counter()
        for site in sites:
            vals={v[field] for v in metadata[site]}
            label="inconsistent" if len(vals)!=1 else vals.pop()
            if label!="inconsistent":
                label=shore(label) if field in DISTANCES else (label or "unknown")
            count[label]+=1
        ans[field]=dict(count)
    return ans


def summarize(selected,calls,named,history):
    roles=Counter(v[1] for v in selected)
    sources=[v for v in named if v["role"]=="nonship"]
    positions=np.array([v["position"] for v in sources])
    tree=cKDTree(positions)
    metadata=defaultdict(list)
    for s in sources:metadata[s["site"]].append(s["metadata"])
    grouped=defaultdict(list); used_events=set(); edges=[]; exclusive=set(); ambiguous=0
    for _,role,_,i in selected:
        if role!="explicit_nonship":continue
        _,pos,chip=calls[i]
        all_d=np.linalg.norm(positions-pos,axis=1)
        near=tree.query_ball_point(pos,200)
        assert set(near)==set(np.flatnonzero(all_d<=200)) and near
        j=min(near,key=lambda k:(all_d[k],sources[k]["key"]))
        used_events.add(sources[j]["key"])
        compatible={sources[k]["site"] for k in near}
        edges.append(compatible)
        if len(compatible)>1:ambiguous+=1
        else:exclusive.update(compatible)
        grouped[sources[j]["site"]].append((chip,pos))
    n=len(grouped); raw=roles["explicit_nonship"]
    lo,hi=ambiguous_bounds(edges)
    assert len(exclusive)<=lo<=n<=hi
    counts=sorted((len(q) for q in grouped.values()),reverse=True)
    def split(count):
        if count==1:return "one"
        if count<5:return "two_to_four"
        if count<10:return "five_to_nine"
        return "at_least_ten"
    multi_crops=far_pairs=0
    for obs in grouped.values():
        multi_crops+=int(len({c for c,_ in obs})>1)
        if len(obs)>1:
            xyzs=np.array([p for _,p in obs])
            far_pairs+=int(any(np.linalg.norm(xyzs-p,axis=1).max()>75 for p in xyzs))
    paid=roles["explicit_nonship"]+roles["duplicate"]+roles["unmatched"]
    point_history=history.lookup([xyz(*s) for s in grouped])
    sites_in_old={s for s,keep in zip(grouped,eligible(point_history,2)) if keep}
    return dict(original_roles={k:roles[k] for k in ROLES},benchmark_penalties=paid,
            nearest_explicit_event_ids=len(used_events),nearest_distinct_nonship_locations=n,
            repeated_alarms_at_assigned_location=raw-n,location_count_if_arbitrarily_compatible_min_max=[lo,hi],
            locations_forced_by_at_least_one_single_choice= len(exclusive),
            alarms_with_multiple_compatible_explicit_locations=ambiguous,
            locations_by_alarm_multiplicity=dict(Counter(split(v) for v in counts)),
            maximum_alarms_at_one_location=max(counts,default=0),
            top_five_locations_alarms=sum(counts[:5]),top_ten_locations_alarms=sum(counts[:10]),
            locations_with_multiple_source_chips=multi_crops,locations_with_alarm_pair_over_75m=far_pairs,
            explicit_alarms_assigned_to_two_date_covered_reference_centres=sum(len(grouped[s]) for s in sites_in_old),
            penalties_after_one_explicit_alarm_per_nearest_location=paid-raw+n,
            unique_nonship_and_unmatched_if_all_duplicate_ship_alarms_also_merged=n+roles["unmatched"],
            assigned_location_history=context(grouped,history),
            assigned_location_source_labels=profile(grouped,metadata)),set(grouped)


def inputs(day,history):
    assert day in DAYS
    folder,native,pred=admission(day)
    source=folder/"source.csv"
    spec=read(folder/"selection.json");scene=spec["product"]
    water,=read(folder/"water_ne.geojson")["features"];region=prep(shape(water["geometry"]))
    regions={scene:region}
    named=census(source,scene,region)
    events=reference_by_product(source,regions)[scene]
    assert len(events)==len(named) and all(k==v["role"] and np.array_equal(x,v["position"])
                                    for (k,x),v in zip(events,named))
    pieces={str(p["properties"]["id"]):prep(shape(p["geometry"])) for p in read(folder/"searchable.geojson")["features"]}
    args=SimpleNamespace(validation=native,safe=ROOT/"engineering_local/safe_annotations",predictions=pred,format="projected")
    calls=geocode(args,regions,pieces,len(spec["chart_ids"]))[scene]
    cuts=read(ROOT/"historical_revisit/calibration.json")["baseline"]
    fixed={"strict":cuts["best_budget"],"fixed_0_5":.5,"loose":cuts["first80"]}
    calls=[c for c in calls if c[0]>=min(fixed.values())]
    withheld=eligible(history.lookup([p for _,p,_ in calls]),2)
    return water,named,events,calls,withheld,fixed


def run(day,history):
    water,named,events,calls,withheld,fixed=inputs(day,history)
    official=read(ROOT/"historical_revisit"/(day+".json"))["ne"]
    gr=defaultdict(list)
    for r in named:
        if r["role"]=="nonship":gr[r["site"]].append(r["metadata"])
    results={};sites_by_mode={}
    for mode,indices in [("baseline",np.arange(len(calls))),("two_dates",np.flatnonzero(~withheld))]:
        chosen=replay(events,calls,indices)
        result={};sites_by_mode[mode]={}
        for name,threshold in fixed.items():
            row,sites=summarize([q for q in chosen if q[0]>=threshold],calls,named,history)
            sites_by_mode[mode][name]=sites
            if name in ("strict","loose"):
                which="best_budget" if name=="strict" else "first80"
                earlier=official["models"][mode]["frozen_common"][which]["score"]
                assert all(row["original_roles"][k]==earlier["breakdown"].get(k,0) for k in ROLES)
                assert row["benchmark_penalties"]==earlier["fp"]
            result[name]=row
        results[mode]=result
    paired={}
    for name in fixed:
        old,new=(sites_by_mode[mode][name] for mode in ("baseline","two_dates"))
        paired[name]=dict(disappeared=len(old-new),new_after_reassociation=len(new-old),retained=len(old&new))
    return dict(area_km2=water["properties"]["area_km2"], reference_counts=dict(Counter(i["role"] for i in named)),
                distinct_annotated_nonship_locations=len(gr),full_nonship_source_profile=profile(gr,gr),
                full_nonship_history=context(gr,history),thresholds=fixed, results=results,paired_site_changes=paired)


def main():
    history=History()
    result={day:run(day,history) for day in DAYS}
    assert result[DAYS[1]]["results"]["baseline"]==result[DAYS[1]]["results"]["two_dates"]
    out=dict(source_model="early focused-SAR-trained VH detector, measured VH RD input",dates=result,
             event_distance_m=200,cross_chart_suppression_m=75,calibration_date="20200706",
             roles_reproduced_for_all_original_points=True,source_positions_or_identifiers_exported=False)
    (HERE/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
