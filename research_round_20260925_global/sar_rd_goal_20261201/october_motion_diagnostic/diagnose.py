"""Anonymous diagnostic of candidate proximity in the single archived civilian passage."""
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Point

from physical import HERE,ROOT,DATA,GEO,P2G,read,write,digest,read_historical,summary


def index(points):
    return {int(g):(np.flatnonzero(points[:,0]==g),cKDTree(points[points[:,0]==g,1:]))
            for g in np.unique(points[:,0])}


def search(points,tree,where):
    vals=[]
    for key,rows in where.items():
        for site,xy in rows:
            ids,t=tree[site.group]
            dist,k=t.query(xy)
            vals.append((key,dist,int(ids[k]),site,xy))
    return vals


def assignment(points,tree,where,rad):
    edges={}
    keys=sorted(where)
    for i,key in enumerate(keys):
        for site,xy in where[key]:
            ids,t=tree[site.group]
            for k in t.query_ball_point(xy,rad):
                j=int(ids[k]);d=np.linalg.norm(xy-points[j,1:])
                edges[i,j]=min(d,edges.get((i,j),np.inf))
    cols={j:i for i,j in enumerate(sorted({j for i,j in edges}))}
    n=len(keys);m=len(cols)
    cost=np.full((n,m+n),2.*(n+1));cost[:,m:]=n+1
    for (i,j),d in edges.items():cost[i,cols[j]]=d/rad
    r,c=linear_sum_assignment(cost)
    return {keys[i] for i,j in zip(r,c) if j<m}


def local_vector(site,xy):
    angle,_,d=GEO.inv(*site.ll,*P2G.transform(*xy))
    return d*np.array([np.sin(np.radians(angle)),np.cos(np.radians(angle))])


def difference(a,baseline):
    return dict(n=len(a),smaller=int(np.sum(a<baseline-1e-6)),same=int(np.sum(np.abs(a-baseline)<=1e-6)),
                larger=int(np.sum(a>baseline+1e-6)))


def main():
    frozen=read(HERE.parent/"scandinavia_candidate_union/blind.json")["dates"]["20241026"]
    local=DATA/"scandinavia_candidate_union/blind_20241026.npz"
    assert digest(local)==frozen["blind_hash"]
    with np.load(local) as z:
        pools={k:z[k] for k in ("classic_after","cnn_after","union_after","classic_low","cnn_low","mixed_low")}
    trees={k:index(p) for k,p in pools.items()}
    ref,sites,domains,qa=read_historical()
    ordered=sorted(k for k in sites if sites[k])
    no_velocity=sum(not v for v in sites.values())
    fixed_where={k:[(s,s.xy) for s in sites[k]] for k in ordered}
    union=pools["union_after"]
    # To keep the exact pre-existing 4-case choice even if a later speed is missing,
    # the original no-velocity-needed lookup is computed separately on the full cohort.
    previous={}
    for name,p in pools.items():
        hits=set()
        for k,obs in ref.items():
            if any(trees[name][g][1].query(xy)[0]<=240 for g,xy in obs.items()):
                hits.add(k)
        previous[name]=hits
    missing=set(ref)-previous["union_after"]
    assert len(missing)==4 and len(previous["union_after"])==10
    scope={"all_eligible_speed":set(ordered),"previous_four_missing":set(ordered)&missing}
    prev_bursts={k:len(ref[k]) for k in ref}
    qa.update(previous_missing_four=len(missing),previous_four_with_speed=len(scope["previous_four_missing"]),
        previous_four_burst_contacts=sum(prev_bursts[k] for k in missing),
        previous_four_with_multiple_bursts=sum(prev_bursts[k]>1 for k in missing),
        original_static_known_within_240m={k:len(v) for k,v in previous.items()},
        original_both=sum(k in previous["cnn_after"] and k in previous["classic_after"] for k in ref),
        original_missing_four_with_a_classical_match=len(missing & previous["classic_after"]),
        original_missing_four_with_a_cnn_match=len(missing & previous["cnn_after"]))
    write(HERE/"physical.json",qa)
    anchors={}
    for name,p in pools.items():
        best={}
        for k,d,j,s,_ in search(p,trees[name],fixed_where):
            if k not in best or d<best[k][0]:
                best[k]=d,j,s
        anchors[name]=best
    def compare(mode,offset=0):
        pred={k:[] for k in ordered}
        deltas={}
        outside=0
        for i,k in enumerate(ordered):
            for s in sites[k]:
                if mode=="stationary":vel=np.zeros(2)
                elif mode=="physical":vel=s.en
                elif mode=="reverse":vel=-s.en
                else:
                    donor=ordered[(i+offset)%len(ordered)]
                    vel=min(sites[donor],key=lambda item:abs(item.utc-s.utc)).en
                delta=s.delta(vel)
                new=s.project_delta(delta)
                deltas[k,s.group]=delta
                if domains[s.group].covers(Point(*new)):
                    pred[k].append((s,new))
                else:outside+=1
        ret={}
        for name,p in pools.items():
            inside={scope_name:dict() for scope_name in scope}
            for rad in (120,200,240):
                # Global assignment first preserves one physical report per distinct reference.
                h=assignment(p,trees[name],pred,rad)
                for label,keep in scope.items():
                    inside[label][f"matched_{rad}m"]=len(keep&h)
            for label,keep in scope.items():
                d0=[];d=[];cross=[];along=[];cross0=[];along0=[]
                allnear=search(p,trees[name],{k:pred[k] for k in keep})
                nearest={}
                for k,dist,idx,site,_ in allnear:
                    if k not in nearest or dist<nearest[k][0]:
                        nearest[k]=(dist,idx,site)
                retained_peak=0
                new_along=[];new_cross=[]
                near0=[];near1=[];distance=[]
                for k in sorted(keep):
                    old,j,s=anchors[name][k]
                    q=local_vector(s,p[j,1:])
                    a=s.along_en
                    u=np.array([-a[1],a[0]])
                    residual=q-deltas[k,s.group]
                    d0.append(np.linalg.norm(q));d.append(np.linalg.norm(residual))
                    along0.append(abs(q@a));along.append(abs(residual@a))
                    cross0.append(abs(q@u));cross.append(abs(residual@u))
                    if k in nearest:
                        new_distance,new_idx,new_site=nearest[k]
                        retained_peak+=int(new_idx==j)
                        new_r=local_vector(new_site,p[new_idx,1:])-deltas[k,new_site.group]
                        direction=new_site.along_en
                        new_along.append(abs(new_r@direction))
                        new_cross.append(abs(new_r@np.array([-direction[1],direction[0]])))
                        near1.append(new_distance);near0.append(old)
                    distance.append(np.linalg.norm(deltas[k,s.group]))
                ms=inside[label]
                ms.update(n=len(keep),new_position_inside_for_at_least_one_contact=sum(bool(pred[k]) for k in keep),
                          nearest_candidate_remains_same_index=retained_peak,
                          median_new_candidate_along_abs_m=float(np.median(new_along)) if new_along else None,
                          median_new_candidate_cross_abs_m=float(np.median(new_cross)) if new_cross else None,
                          nearest_changes_within_domain=difference(np.array(near1),np.array(near0)),
                          median_distance_to_any_candidate_m=float(np.median(near1)) if near1 else None,
                          median_predicted_shift_of_fixed_candidate_observation_m=float(np.median(distance)) if distance else None,
                          median_fixed_candidate_total_residual_m=float(np.median(d)) if d else None,
                          median_fixed_candidate_along_abs_m=float(np.median(along)) if along else None,
                          median_fixed_candidate_cross_abs_m=float(np.median(cross)) if cross else None,
                          fixed_candidate_total_changes=difference(np.asarray(d),np.asarray(d0)),
                          fixed_candidate_along_changes=difference(np.asarray(along),np.asarray(along0)),
                          fixed_candidate_cross_changes=difference(np.asarray(cross),np.asarray(cross0)))
            ret[name]=inside
        return dict(contacts_predicted_outside_original_core=outside,results=ret)
    static=compare("stationary")
    physical=compare("physical")
    reverse=compare("reverse")
    shuffled=[compare("permuted",offset=i) for i in range(1,len(ordered))]
    random={}
    for name in pools:
        random[name]={}
        for label in scope:
            dev={}
            for metric in ("matched_120m","matched_200m","matched_240m","median_distance_to_any_candidate_m",
                           "median_fixed_candidate_along_abs_m","median_fixed_candidate_cross_abs_m",
                           "median_fixed_candidate_total_residual_m"):
                values=[out["results"][name][label][metric] for out in shuffled]
                dev[metric]=summary([v for v in values if v is not None])
            random[name][label]=dev
    old_results=read(HERE.parent/"scandinavia_candidate_union/results_20241026.json")["scores"]
    if not no_velocity and sum(len(v) for v in sites.values())==sum(len(v) for v in ref.values()):
        for name in pools:
            for r in (120,200,240):
                assert static["results"][name]["all_eligible_speed"][f"matched_{r}m"]==old_results[name][str(r)]["matches"]
    write(HERE/"results.json",dict(historical_passes=1,eligible=len(ref),known_with_speed=len(ordered),
          previous_four_with_speed=len(scope["previous_four_missing"]),stationary=static,physical=physical,
          reversed=reverse,all_nonzero_circular_velocity_offsets=len(shuffled),permuted=random,
          exploratory_preexisting_56_report_sets=["classic_low","cnn_low","mixed_low"],corrected_deployment_score=None,whole_sea_precision=None))


if __name__=="__main__":
    main()

