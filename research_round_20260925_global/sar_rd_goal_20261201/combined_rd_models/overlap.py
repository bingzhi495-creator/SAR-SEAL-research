"""Separate shared reference identities, repeated false calls and a truth-assisted upper bound."""
from collections import Counter
import numpy as np
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

from inputs import ROOT,OUT,TEST,get_truth,load,map_scope,save,streams
from score_ground import mark_scene,metrics


def assign(events,calls):
    gt=np.array([p for k,p in events])
    tree=cKDTree(gt)
    hit=set()
    groups={k:[] for k in ("tp","duplicate","explicit_nonship","ignored","unmatched")}
    for rank,pt,_ in sorted(calls,key=lambda t:-t[0]):
        close=sorted(tree.query_ball_point(pt,200),key=lambda j:np.linalg.norm(gt[j]-pt))
        other=next((j for j in close if events[j][0]=="ship" and j not in hit),None)
        if other is not None:
            hit.add(other)
            tag="tp"
        else:
            for tag,kind in (("duplicate","ship"),("ignored","uncertain"),("explicit_nonship","nonship")):
                other=next((j for j in close if events[j][0]==kind),None)
                if other is not None:
                    break
            else:
                tag="unmatched"
        groups[tag].append((other,pt))
    marks,_=mark_scene(events,calls)
    assert Counter(k for _,k in marks)==Counter({k:len(v) for k,v in groups.items() if v})
    return groups


def within_pairs(a,b,distance):
    if not (len(a) and len(b)):
        return []
    aa=np.array(a)
    bb=np.array(b)
    tree=cKDTree(bb)
    possible=[]
    for i,p in enumerate(aa):
        possible.extend((float(np.linalg.norm(p-bb[j])),i,j) for j in tree.query_ball_point(p,distance))
    used_i,used_j=set(),set()
    pairs=[]
    for _,i,j in sorted(possible):
        if i not in used_i and j not in used_j:
            pairs.append((i,j))
            used_i.add(i)
            used_j.add(j)
    return pairs


def upper_bound(a,b,truth):
    gt=np.array([v for k,v in truth if k=="ship"])
    pos=np.array([v for _,v,_ in a+b]).reshape(-1,3)
    graph=cKDTree(gt).sparse_distance_matrix(cKDTree(pos),200,output_type="coo_matrix").tocsr()
    return int(np.count_nonzero(maximum_bipartite_matching(graph,perm_type="column")!=-1))


def run():
    calls=streams(TEST)
    truth=get_truth(TEST)
    r=assign(truth,calls["r34"])
    area=map_scope(TEST)[2]
    locks=load(ROOT/"rolling_proposals/expanded/selection.json")["thresholds"]
    source=load(ROOT/"teacher_cohort_overlap/score_official_20200724.json")["rd_only"]["previous_box"]
    raw=load(ROOT/"teacher_direct_rd/score_raw.json")["operating_points"]["author_vessel"]["original_domain"]
    assert metrics(Counter({k:len(v) for k,v in r.items() if v}),154,area,None)==raw
    summary={}
    for tier,cut in locks.items():
        box=[c for c in calls["box"] if c[0]>=cut]
        b=assign(truth,box)
        s=metrics(Counter({k:len(v) for k,v in b.items() if v}),154,area,cut)
        assert source[tier]["score"]==s
        report={}
        for name in ("tp","explicit_nonship","duplicate","ignored"):
            ac,bc=Counter(k for k,_ in r[name]),Counter(k for k,_ in b[name])
            report[name]=dict(r34_calls=sum(ac.values()),box_calls=sum(bc.values()),r34_distinct=len(ac),box_distinct=len(bc),
                shared_distinct=len(ac.keys()&bc.keys()),r34_only_distinct=len(ac.keys()-bc.keys()),
                box_only_distinct=len(bc.keys()-ac.keys()),union_distinct=len(ac.keys()|bc.keys()),
                same_id_call_multiplicity_overlap=sum((ac&bc).values()))
        unk1=[p for _,p in r["unmatched"]]
        unk2=[p for _,p in b["unmatched"]]
        report["source_identity_unknown"]=dict(r34=len(unk1),box=len(unk2),nearby_pairs_75m=len(within_pairs(unk1,unk2,75)))
        report["oracle_maximum_bipartite_union_tp"]=upper_bound(calls["r34"],box,truth)
        summary[tier]=report
    save(OUT/"overlap_20200724.json",dict(reference_ships=154,historical_diagnostic=True,
        r34_source="published author vessel threshold on raw 20log RD amplitude",box_thresholds=locks,tiers=summary))


if __name__=="__main__":
    run()
