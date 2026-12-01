"""Recount published developmental RD peaks, then bound distinct errors in optimistic accounting."""
from collections import Counter
from pathlib import Path
import argparse
import json
import sys
import math

import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PREV=ROOT/"ossdd_dense_adaptation"
sys.path.insert(0,str(PREV))
from adapt import LATE,read_truth,scan
from evaluate import xyz
scan.geolibs()
sys.path.insert(0,str(ROOT/"nonship_event_audit"))
from nonship_event_audit.audit import ambiguous_bounds as admissible_bounds, census
from independent import min_cover
from shapely.prepared import prep


def read(path):
    return json.loads(path.read_bytes())


def classify(calls,ref):
    # All distances are computed in ordinary batches, independently of the original k-d trees.
    xyz_ref=np.stack([p for _,p in ref])
    roles=np.array([k for k,_ in ref])
    nonship_pos,inverse=np.unique(xyz_ref[roles=="nonship"],axis=0,return_inverse=True)
    site=np.full(len(roles),-1,int)
    site[roles=="nonship"]=inverse
    used=set()
    labels,ship_edges,site_edges=[],[],[]
    for start in range(0,len(calls),512):
        points=np.stack([p for _,p,_ in calls[start:start+512]])
        for distance in cdist(points,xyz_ref):
            near=np.flatnonzero(distance<=200)
            near=near[np.argsort(distance[near],kind="stable")]
            ships=near[roles[near]=="ship"]
            available=next((i for i in ships if i not in used),None)
            candidates=()
            if available is not None:
                labels.append("tp")
                used.add(available)
            elif len(ships):
                labels.append("duplicate")
            elif np.any(roles[near]=="uncertain"):
                labels.append("ignored")
            elif len(near):
                assert (roles[near]=="nonship").all()
                labels.append("explicit_nonship")
                candidates=tuple(dict.fromkeys(site[near].tolist()))
            else:
                labels.append("unmatched")
            ship_edges.append(ships)
            site_edges.append(candidates)
    return np.array(labels),ship_edges,site_edges,len(nonship_pos)


def describe(end, scores, labels, site_edges, n, area):
    cut=int(end)+1
    counts=Counter(labels[:cut])
    edges=[s for s in site_edges[:cut] if s]
    floor,ceiling=admissible_bounds(edges)
    nearest=len({s[0] for s in edges})
    assert floor<=nearest<=ceiling<=len(edges)
    tp=counts["tp"]
    fp=counts["explicit_nonship"]+counts["duplicate"]+counts["unmatched"]
    return dict(score=float(scores[end]),alarms=cut,known_ships=tp,missed=n-tp,recall=tp/n,
                benchmark_extras=fp,extra_explicit_nonship=counts["explicit_nonship"],extra_duplicate=counts["duplicate"],
                extra_unmatched=counts["unmatched"],ignored_uncertain=counts["ignored"],precision=tp/(tp+fp) if tp+fp else None,
                nonship_sites_minimum=floor,nonship_sites_nearest=nearest,nonship_sites_maximum=ceiling,
                nonship_alarms_with_multiple_possible_sites=sum(len(s)>1 for s in edges),
                optimistic_distinct_sites_precision=tp/(tp+floor) if tp+floor else None,
                optimistic_distinct_sites_density_per_1000=1000*floor/area)


def oracle(ends,labels,ship_edges,site_edges,nrefs,site_budget):
    # The minimum required cover cannot shrink when a lower score adds more alarms.
    lo,hi=-1,len(ends)
    while hi-lo>1:
        k=(lo+hi)//2
        edges={frozenset(s) for s in site_edges[:ends[k]+1] if s}
        if min_cover(edges)<=site_budget:
            lo=k
        else:
            hi=k
    cut=0 if lo<0 else ends[lo]+1
    limited=[s for s in site_edges[:cut] if s]
    lower=min_cover(limited)
    next_floor=None if hi==len(ends) else min_cover([s for s in site_edges[:ends[hi]+1] if s])
    assert lower<=site_budget and (next_floor is None or next_floor>site_budget)
    rows,cols=[],[]
    for i,ref in enumerate(ship_edges[:cut]):
        rows.extend([i]*len(ref))
        cols.extend(ref)
    graph=csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(cut,nrefs))
    best=int((maximum_bipartite_matching(graph,perm_type="column")>=0).sum()) if cut else 0
    greedy=int((labels[:cut]=="tp").sum())
    assert best>=greedy
    return dict(last_complete_score_group_alarms=int(cut),min_nonship_sites_at_group=lower,
                min_sites_at_next_complete_group=next_floor,greedy_ships_at_group=greedy,
                next_complete_group_size=(int(ends[hi]+1-cut) if hi<len(ends) else None),
                maximum_reassigned_ships_at_group=best)


def run(data):
    full,entries,aff,inverse=read_truth(LATE,data)
    kept=[(kind,pos) for kind,pos,_,_ in entries]
    _,cover,_,water,properties,*_=scan.geometry(LATE)
    source=census(cover/"source.csv",properties["product"],prep(water))
    confidence={}
    for record in source:
        if record["role"]=="nonship":
            confidence.setdefault(tuple(record["position"]),set()).add(record["metadata"]["confidence"])
    prior=read(PREV/(LATE+"_scores.json"))
    early=read(PREV/"thresholds.json")
    checked=read(PREV/"verification.json")["per_date"][LATE]["posthoc_full_tied_score_group_rd_budget_diagnostic"]
    result={}
    for name,truth,area in (("searchable",kept,prior["searchable_area_km2"]),("original",full,prior["original_area_km2"])):
        n=sum(role=="ship" for role,_ in truth)
        required=math.ceil(.8*n)
        assert math.floor(area/1000)==3
        by_model={}
        mandatory=[]
        possible=[]
        positions=np.unique(np.stack([p for role,p in truth if role=="nonship"]),axis=0)
        levels=[confidence[tuple(row)] for row in positions]
        assert all(len(v)==1 and v.issubset({"HIGH","MEDIUM"}) for v in levels)
        high={i for i,v in enumerate(levels) if v=={"HIGH"}}
        with np.load(data/PREV.name/(LATE+".npz"),allow_pickle=False) as cache:
            for k in checked:
                arr=cache[k]
                scores=arr[:,0]
                assert (np.diff(scores)<=0).all()
                labels,ship_edges,site_edges,ns=classify(xyz(arr,inverse,aff),truth)
                ends=np.flatnonzero(np.r_[scores[:-1]!=scores[1:],True])
                t=np.cumsum(labels=="tp")
                first=int(ends[np.flatnonzero(t[ends]>=required)[0]])
                relaxed=describe(first,scores,labels,site_edges,n,area)
                edges=[s for s in site_edges[:first+1] if s]
                # Any edge with a non-HIGH option can be assigned for free when minimizing HIGH sites.
                only_high=[s for s in edges if set(s).issubset(high)]
                minimum_high=min_cover(only_high)
                assert minimum_high==admissible_bounds(only_high)[0]
                relaxed["minimum_different_HIGH_nonship_locations"]=minimum_high
                mandatory.append({s[0] for s in edges if len(s)==1})
                possible.append(set().union(*map(set,edges)))
                origin=early[k]["cal_strict"]
                locked=None
                if origin is not None:
                    end=np.flatnonzero(scores>=origin)
                    if not len(end):
                        raise ValueError("Empty operating point needs explicit empty-case reporting")
                    locked=describe(end[-1],scores,labels,site_edges,n,area)
                    locked["early_threshold"]=origin
                    ref=prior["results"][k][name]["cal_strict"]
                    assert locked["known_ships"]==ref["tp"] and locked["benchmark_extras"]==ref["fp"]
                if name=="searchable":
                    assert relaxed["benchmark_extras"]==checked[k]["fewest_extra_at_recall80"]
                ceiling=oracle(ends,labels,ship_edges,site_edges,len(truth),3)
                ceiling["maximum_optimistic_recall"]=ceiling["maximum_reassigned_ships_at_group"]/n
                ceiling["can_meet_recall80"]=ceiling["maximum_reassigned_ships_at_group"]>=required
                by_model[k]=dict(posthoc_first_80=relaxed,early_locked_strict=locked,
                                 generous_oracle_at_three_distinct_sites=ceiling)
        result[name]=dict(area_km2=area,known_ship_references=n,distinct_nonship_reference_locations=ns,
            required_known_matches=required,budget_distinct_locations=3,models=by_model,
            seven_model_common_nonship_site_lower=len(set.intersection(*mandatory)),
            seven_model_common_nonship_site_upper=len(set.intersection(*possible)),
            nonship_confidence_by_position={"HIGH":len(high),"MEDIUM":len(positions)-len(high)},
            seven_model_common_mandatory_HIGH=len(high & set.intersection(*mandatory)),
            seven_model_common_possible_HIGH_upper=len(high & set.intersection(*possible)))
    out=dict(historical_development_date=LATE,comparison_proposed_after_scoring=True,
             original_association_radius_m=200,original_suppression_radius_m=240,training_updates=0,results=result)
    (HERE/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    run(p.parse_args().data)
