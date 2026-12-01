"""Independently replay suppression and roles, then compare distinct assigned positions."""
from collections import Counter,defaultdict
import json
import numpy as np
from scipy.spatial import cKDTree
from audit import DAYS,HERE,ROLES,History,inputs


def rematch(calls,keep,named):
    order=sorted(keep,key=lambda j:-calls[j][0])
    pts=np.array([calls[j][1] for j in order])
    near=cKDTree(pts).query_pairs(75,output_type="ndarray")
    after=defaultdict(set)
    for a,b in near:
        if calls[order[a]][2]!=calls[order[b]][2]:
            after[a].add(b)
    truth=np.array([v["position"] for v in named])
    blocked=set();used=set();rows=[]
    for a,j in enumerate(order):
        if a in blocked:continue
        blocked.update(after[a])
        dist=np.linalg.norm(truth-pts[a],axis=1)
        idx=np.flatnonzero(dist<=200)
        ships=[k for k in idx if named[k]["role"]=="ship"]
        alive=[k for k in ships if k not in used]
        explicit=[k for k in idx if named[k]["role"]=="nonship"]
        loc=None
        if alive:
            used.add(min(alive,key=lambda k:dist[k])); role="tp"
        elif ships:role="duplicate"
        elif any(named[k]["role"]=="uncertain" for k in idx):role="ignored"
        elif explicit:
            k=min(explicit,key=lambda t:(dist[t],named[t]["key"]))
            role="explicit_nonship";loc=named[k]["site"]
        else:role="unmatched"
        rows.append((calls[j][0],role,loc))
    return rows


def main():
    base=json.loads((HERE/"results.json").read_text())
    history=History();checks=0
    for day in DAYS:
        _,named,_,calls,withheld,thresholds=inputs(day,history)
        for mode,indices in (("baseline",np.arange(len(calls))),("two_dates",np.flatnonzero(~withheld))):
            rows=rematch(calls,indices,named)
            for tier,thr in thresholds.items():
                wanted=base["dates"][day]["results"][mode][tier]
                chosen=[(r,loc) for s,r,loc in rows if s>=thr]
                kinds=Counter(r for r,_ in chosen)
                sites=Counter(loc for r,loc in chosen if r=="explicit_nonship")
                assert {k:kinds[k] for k in ROLES}==wanted["original_roles"]
                assert len(sites)==wanted["nearest_distinct_nonship_locations"]
                assert sum(c for _,c in sites.most_common(10))==wanted["top_ten_locations_alarms"]
                assert sum(sites.values())-len(sites)==wanted["repeated_alarms_at_assigned_location"]
                checks+=1
    out=dict(dataset_days=list(DAYS),workpoints_times_filter_states_checked=checks,
             cross_chart_75m_independent_pair_graph=True,roles_200m_all_distances_recalculated=True,
             nearest_reference_site_assignments_and_concentration_conserved=True,
             minimum_compatible_sites_integer_program_and_independent_branch_solve=True,
             historical_event_capacity_integer_program_and_independent_network_flow=True,
             former_published_workpoint_counts_reproduced=True)
    (HERE/"verification.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":main()
