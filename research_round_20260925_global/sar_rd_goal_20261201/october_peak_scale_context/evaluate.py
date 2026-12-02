"""Open archived anonymous ground/apparent references after every fixed ranking has been saved."""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from shapely.geometry import Point

from rank import HERE,WORK,NAMES,CAPS,digest,get,put
sys.path.insert(0,str(HERE.parent/"october_motion_diagnostic"))
from physical import read_historical


def match(points,reference,radius):
    entities=sorted(reference)
    edges={}
    for g in np.unique(points[:,0]).astype(int):
        ix=np.flatnonzero(points[:,0]==g)
        tree=cKDTree(points[ix,1:])
        for i,k in enumerate(entities):
            if g in reference[k]:
                p=reference[k][g]
                for j in ix[tree.query_ball_point(p,radius)]:
                    edges[i,int(j)]=np.linalg.norm(points[j,1:]-p)
    cols={j:c for c,j in enumerate(sorted({j for i,j in edges}))}
    m=len(cols);n=len(entities)
    cost=np.full((n,m+n),2.*(n+1))
    cost[:,m:]=n+1
    for (i,j),d in edges.items():
        cost[i,cols[j]]=d/radius
    r,c=linear_sum_assignment(cost)
    hit={entities[i] for i,j in zip(r,c) if j<m}
    graph=cost[:,:m]<=1
    def number(adj):
        if not adj.size:
            return 0
        return int(np.count_nonzero(maximum_bipartite_matching(csr_matrix(adj),perm_type="column")>=0))
    assert number(graph)==len(hit)
    optional=sum(number(np.delete(graph,i,axis=0))==len(hit) for i,k in enumerate(entities) if k in hit)
    return hit,dict(hits=len(hit),missed=n-len(hit),unassociated_reports=len(points)-len(hit),
                    optional_matched_references=optional)


def run(support_only=False):
    receipt=get(HERE/"blind.json")
    assert "score_cut_diagnostics" in receipt
    dest=WORK/"ranking.npz"
    assert digest(dest)==receipt["rank_file_digest"]
    with np.load(dest) as raw:
        loc=raw["locations"];orders=raw["ranks"]
    if support_only:
        supplemental=get(HERE/"support_blind.json")
        source=WORK/"common_support.npy"
        assert supplemental["source_receipt"]==digest(HERE/"blind.json") and supplemental["support_digest"]==digest(source)
        flag=np.load(source)
        assert len(flag)==len(loc) and flag.sum()==supplemental["admitted"]
        new_index=np.cumsum(flag)-1
        orders=np.stack([new_index[v[flag[v]]] for v in orders])
        loc=loc[flag]
    original,sites,domains,_=read_historical()
    apparent={}
    outside=0
    for key,records in sites.items():
        dest={}
        for s in records:
            p=s.project_delta(s.delta(s.en))
            if domains[s.group].covers(Point(*p)):
                dest[s.group]=p
            else:
                outside+=1
        apparent[key]=dest
    assert len(original)==len(apparent)==14 and sum(map(len,original.values()))==16
    old=get(HERE.parent/"scandinavia_candidate_context/results_20241026.json")
    result={}
    for ref_name,refs in (("ground",original),("apparent",apparent)):
        summary={}
        for cap in CAPS:
            methods={};ids={}
            for j,name in enumerate(NAMES):
                pts=loc[orders[j,:cap]]
                counts={}
                for radius in (200,240):
                    found,counts[str(radius)]=match(pts,refs,radius)
                    ids[name,radius]=found
                    if not support_only and ref_name=="ground" and radius==240 and name in ("cnn","original_z"):
                        prev=old["working_points"]["low" if cap==56 else "medium"]["measures"]
                        assert len(found)==prev["cnn" if name=="cnn" else "classical_z"]["240"]["hits"]
                methods[name]=counts
            pairs={}
            for radius in (200,240):
                comparisons={}
                for left,right in (("point_near","point_far"),("area_near","area_far"),
                         ("point_near","area_near"),("point_far","area_far"),
                         ("original_z","point_near"),("original_z","point_far"),
                         ("original_z","area_near"),("original_z","area_far")):
                    a,b=ids[left,radius],ids[right,radius]
                    comparisons[f"{left}_to_{right}"]=dict(retained=len(a&b),gained=len(b-a),lost=len(a-b),
                        neither=len(refs)-len(a|b),two_maximum_match_sets_unique=bool(
                        methods[left][str(radius)]["optional_matched_references"]==0 and
                        methods[right][str(radius)]["optional_matched_references"]==0))
                pairs[str(radius)]=comparisons
            summary[str(cap)]=dict(methods=methods,paired_changes=pairs)
        upper={}
        for rad in (200,240):
            _,upper[str(rad)]=match(loc,refs,rad)
        result[ref_name]=dict(budgets=summary,coverage_ceiling=upper)
    if not support_only:
        assert result["ground"]["coverage_ceiling"]["240"]["hits"]==9
    put(HERE/("support_results.json" if support_only else "results.json"),dict(reference_vessels=14,ground_reference_group_pairs=16,
        apparent_group_pairs_retained=sum(map(len,apparent.values())),apparent_pairs_outside=outside,
        candidate_count=len(loc),results=result,
        previous_ground_cnn_and_classic_240m_all_budgets_exact=None if support_only else True,
        blind_summary_sha256=digest(HERE/"blind.json"),whole_sea_precision=None,true_false_alarm_count=None))
    for label,rows in result.items():
        print(label,[(n,[d["methods"][k]["240"]["hits"] for k in NAMES]) for n,d in rows["budgets"].items()],flush=True)

if __name__=="__main__":
    run("--support-only" in sys.argv)

