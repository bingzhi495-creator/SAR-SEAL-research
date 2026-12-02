"""Match the sealed historical edge search to known civilian reports and fixed sites in aggregate."""
from collections import Counter
from pathlib import Path
import argparse
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import shapely

from blind_edge import HERE,RULES,read,write,digest
sys.path.insert(0,str(HERE.parent/"independent_public_coastal_pairs"))
from full_verify import reference_inputs,trim


def assign(rows,reference,radius):
    # Only reports in the same segment are eligible. An identity may cover multiple segments and is matched once.
    ids=sorted(reference);n=len(ids)
    if not n or not len(rows):return {},set()
    cols={}
    for r,k in enumerate(ids):
        for g,p in reference[k].items():
            same=np.where(rows[:,0]==g)[0]
            distances=np.linalg.norm(rows[same,2:]-p,axis=1)
            for i,d in zip(same[distances<=radius],distances[distances<=radius]):
                cols[r,int(i)]=float(d)
    if not cols:return {},set()
    exposed=sorted({c for _,c in cols});m=len(exposed);index={c:j for j,c in enumerate(exposed)}
    missing=(n+1)*radius
    costs=np.full((n,m+n),2.*missing)
    costs[:,m:]=missing
    for (r,i),v in cols.items():costs[r,index[i]]=v
    ri,ci=linear_sum_assignment(costs)
    chosen={ids[r]:exposed[c] for r,c in zip(ri,ci) if c<m}
    independent=maximum_bipartite_matching(csr_matrix(costs[:,:m]<=radius),perm_type="column")
    assert len(chosen)==int(np.count_nonzero(independent>=0))
    return chosen,set(exposed)


def classes(ref,meta):
    return dict(sorted(Counter(meta[k] for k in ref if k in meta).items()))


def run(data):
    m=read(HERE/"blind.json");assert not m["uses_positions"]
    cache=data/HERE.name/"private"
    old=read(HERE.parent/"finnish_full_water/results.json")
    dom={rule:{} for rule in RULES}
    for g,marks in m["domain_sha256"].items():
        for rule,h in marks.items():
            p=cache/f"{rule}_{g}.wkb";assert digest(p)==h
            dom[rule][int(g)]=shapely.from_wkb(p.read_bytes())
    for tag,value in m["blind_sha256"].items():
        assert digest(cache/("blind_"+tag+".npz"))==value
    # No reference material has been read before all six blind files are verified.
    project=Path(os.environ["SAR_RD_RESEARCH_ROOT"])
    sys.path.insert(0,str(project/"denmark_rd_blind_search"))
    from associate import associate
    reference={rule:reference_inputs(dom[rule],data) for rule in RULES}
    report={};equal=0;independent_counts=0
    for scope in ("full_bursts","with_partial"):
        selected=m["sets"][scope+"_A"]["groups"]
        old_refs,types,old_sites=reference["A"]
        old_ships=trim(old_refs["receiver",30],selected)
        old_civil={k:v for k,v in old_ships.items() if k in types}
        parent_sites=trim(old_sites,selected)
        for rule in RULES:
            tag=scope+"_"+rule;values=m["sets"][tag]
            tracks,types,fixed=reference[rule]
            sites=trim(fixed,selected);civil={};ships={}
            admission={}
            for (clock,seconds),ref in sorted(tracks.items()):
                all_refs=trim(ref,selected)
                qualified={k:v for k,v in all_refs.items() if k in types}
                b=trim(old_refs[clock,seconds],selected)
                previous={k for k in b if k in types}
                assert set(b)<=set(all_refs) and set(parent_sites)<=set(sites)
                admission[clock+"_"+str(seconds)]=dict(unique_reports=len(all_refs),confirmed_civilian=len(qualified),
                   confirmed_added_to_A=len(set(qualified)-previous),civilian_types=classes(qualified,types),
                   contacts=sum(len(v) for v in all_refs.values()),sites=len(sites),facility_contacts=sum(len(v) for v in sites.values()))
                if (clock,seconds)==("receiver",30):
                    ships,civil=all_refs,qualified
            results={}
            with np.load(cache/("blind_"+tag+".npz")) as outcomes, np.load(cache/f"blind_{scope}_A.npz") as original:
                for name in outcomes.files:
                    rows=outcomes[name];baseline=original[name]
                    assert np.isfinite(rows).all() and len(rows)==values["methods"][name.split("__")[0]]["emitted"][name.split("__")[1]]
                    old_keys={(int(o[0]),o[2],o[3]) for o in baseline}
                    same=sum((int(o[0]),o[2],o[3]) in old_keys for o in rows)
                    added_centers=0
                    for g in selected:
                        centers=rows[rows[:,0]==g,2:]
                        if len(centers):
                            added_centers+=int((~shapely.covers(dom["A"][g],shapely.points(centers))).sum())
                    rs={}
                    for radius in (120,200,240):
                        all_matched,all_near=assign(rows,ships,radius)
                        mat,flag=assign(rows,civil,radius)
                        fix,fn=assign(rows,sites,radius)
                        for candidate_refs,matched in ((ships,all_matched),(civil,mat),(sites,fix)):
                            indices,_=associate(rows[:,[0,2,3]],candidate_refs,radius)
                            assert len(indices)==len(matched)
                            independent_counts+=1
                        record=dict(matched_broadcasts=len(all_matched),civilian_hits=len(mat),civilian_misses=len(civil)-len(mat),
                            hit_newly_eligible_civilian=len(set(mat)-set(old_civil)),facility_hits=len(fix),
                            hits_newly_eligible_facilities=len(set(fix)-set(parent_sites)),unmatched_to_any_report=len(rows)-len(all_matched),
                            near_report_and_site=len(all_near&fn),near_neither_known_category=len(rows)-len(all_near|fn))
                        rs[str(radius)]=record
                        if rule=="A":
                            official=next(it for it in old["cohorts"][scope]["results"]["receiver_30"]["classical_"+name]["radii"] if it["radius_m"]==radius)
                            for a,b in (("matched_broadcasts","broadcast_matches"),("civilian_hits","five_type_matches"),
                                        ("facility_hits","facility_matches"),("near_report_and_site","near_both_categories"),
                                        ("near_neither_known_category","near_neither_known_category")):
                                assert record[a]==official[b]
                            equal+=1
                    results[name]=dict(alarms=len(rows),unchanged_same_group_center_vs_A=same,alarms_outside_Old_same_group_core=added_centers,radii=rs)
            report[tag]=dict(area_km2=values["area_km2"],absolute_original_alarm_caps=values["unchanged_absolute_alarm_caps"],
                            reference=admission,classification_and_detection=results)
    write(HERE/"results.json",dict(primary="full_bursts_B / rd__medium / 240m / receiver_30",original_matching_conditions_reproduced=equal,
        independently_verified_reference_matching_counts=independent_counts,
        results=report, precision_of_complete_sea=None,true_false_alarm_density=None,
        evidence="One previously examined historical acquisition. Sparse public references; unmatched emissions have unknown identity."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);a=p.parse_args();run(a.data)

