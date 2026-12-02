"""Count coverage, exact simultaneously feasible oracle coverage, and fixed-budget matches."""
import argparse
import importlib.util
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import coo_matrix,csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

from materialize import HERE,WORK,DAYS,read,write,digest


def matching_graph(points,refs,rmax=360):
    edges={}
    nearest=np.full(len(refs),np.inf)
    keys=sorted(refs)
    for g in np.unique(points[:,0]):
        idx=np.flatnonzero(points[:,0]==g)
        tree=cKDTree(points[idx,1:])
        for i,key in enumerate(keys):
            if g not in refs[key]:
                continue
            xy=refs[key][g]
            nearest[i]=min(nearest[i],tree.query(xy)[0])
            for j in idx[tree.query_ball_point(xy,rmax)]:
                edges[i,int(j)]=float(np.linalg.norm(xy-points[j,1:]))
    return edges,nearest


def simultaneous(points,edges,upper):
    # Each variable assigns one candidate to one reference. Exclude reuse of a
    # reference and incompatible physical centers, even across different bursts.
    pairs=list(edges)
    if not pairs:
        return 0
    by_ref={};by_candidate={}
    for k,(i,j) in enumerate(pairs):
        by_ref.setdefault(i,[]).append(k)
        by_candidate.setdefault(j,[]).append(k)
    cs=list(by_candidate)
    limits=list(by_ref.values())+list(by_candidate.values())
    for left,right in cKDTree(points[cs,1:]).query_pairs(240):
        limits.append(by_candidate[cs[left]]+by_candidate[cs[right]])
    row_idx=[];col_idx=[]
    for r,ids in enumerate(limits):
        row_idx.extend([r]*len(ids))
        col_idx.extend(ids)
    m=len(pairs)
    matrix=coo_matrix((np.ones(len(row_idx)),(row_idx,col_idx)),shape=(len(limits),m)).tocsr()
    out=milp(-np.ones(m),integrality=np.ones(m),bounds=Bounds(np.zeros(m),np.ones(m)),
             constraints=LinearConstraint(matrix,-np.inf,1),options={"mip_rel_gap":0})
    assert out.success and out.mip_gap<1e-9 and abs(out.fun-round(out.fun))<1e-8
    chosen=[pairs[k] for k in np.flatnonzero(out.x>.5)]
    assert len({i for i,j in chosen})==len(chosen)==len({j for i,j in chosen})
    assert not cKDTree(points[[j for i,j in chosen],1:]).query_pairs(240)
    assert len(chosen)==-round(out.fun)<=upper
    return len(chosen)


def assign(points,full_edges,n,radius,optim):
    edges={ij:d for ij,d in full_edges.items() if d<=radius}
    cols=sorted({j for i,j in edges})
    m=len(cols)
    lookup={j:k for k,j in enumerate(cols)}
    cost=np.full((n,m+n),2*(n+1),float)
    cost[:,m:]=n+1
    for (i,j),d in edges.items():
        cost[i,lookup[j]]=d/radius
    rows,chosen=linear_sum_assignment(cost)
    found=set(rows[chosen<m])
    graph=cost[:,:m]<=1
    def card(a):
        return int(np.count_nonzero(maximum_bipartite_matching(csr_matrix(a),perm_type="column")>=0)) if a.size else 0
    assert card(graph)==len(found)
    ambiguities=sum(card(np.delete(graph,i,axis=0))==len(found) for i in found)
    result=dict(matches=len(found),misses=n-len(found),unassociated=len(points)-len(found),
                ambiguous_matched_identity_count=ambiguities)
    if optim:
        result["simultaneously_feasible_with_240m_suppression"]=simultaneous(points,edges,len(found))
    return result,found


def overlap(a,b,n):
    return dict(both=len(a&b),classic_only=len(a-b),cnn_only=len(b-a),neither=n-len(a|b))


def run(day):
    record=read(HERE/"blind.json")["dates"]
    for d in DAYS:
        assert digest(WORK/f"blind_{d}.npz")==record[d]["blind_hash"]
    # Distinct module name allows the existing October reference loader to import
    # its original score module by name inside its own source tree.
    spec=importlib.util.spec_from_file_location("context_score",HERE.parent/"scandinavia_candidate_context/score.py")
    ctx=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ctx)
    refs=ctx.load_refs(day)
    out={};sets={};agreement={}
    with np.load(WORK/f"blind_{day}.npz") as z:
        for name in z.files:
            xy=z[name]
            edges,nearest=matching_graph(xy,refs)
            nearest_bins=np.histogram(nearest,bins=[-np.inf,120+1e-9,200+1e-9,240+1e-9,360+1e-9,np.inf])[0]
            assert nearest_bins.sum()==len(refs)
            item=dict(total=len(xy),closest_same_burst_counts_le120_le200_le240_le360_beyond=nearest_bins.tolist())
            for r in (120,200,240):
                item[str(r)],sets[name,r]=assign(xy,edges,len(refs),r,name.startswith("union_"))
            out[name]=item
        for label in ("half","low"):
            a,b=z[f"classic_{label}"],z[f"cnn_{label}"]
            other={i:{p[0]:p[1:]} for i,p in enumerate(b)}
            edges,_=matching_graph(a,other)
            table={}
            for radius in (120,200,240):
                metrics,_=assign(a,edges,len(b),radius,False)
                table[str(radius)]=metrics["matches"]
            agreement[label]=dict(single_branch_alarms=len(a),same_burst_maximum_point_pairs=table)
    paired={}
    for k1,k2 in (("classic_before","cnn_after"),("classic_after","cnn_after"),
                  ("classic_low","cnn_low"),("classic_half","cnn_half")):
        paired[k1+"__"+k2]={str(r):overlap(sets[k1,r],sets[k2,r],len(refs)) for r in (120,200,240)}
    for r in (120,200,240):
        assert out["core"][str(r)]["matches"]>=out["union_before"][str(r)]["matches"]>=out["union_after"][str(r)]["matches"]
    write(HERE/f"results_{day}.json",dict(date=day,reference_count=len(refs),vessel_burst_pairs=sum(map(len,refs.values())),
          area_km2=record[day]["area_km2"],scores=out,reference_overlap=paired,
          original_branch_point_proximity=agreement,whole_sea_precision=None,true_false_alarm_density=None))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("day",choices=DAYS)
    run(p.parse_args().day)
