"""Fixed historical workpoints. Compare true and falsified motion under the April evaluation domain."""
from types import SimpleNamespace
import numpy as np
from shapely.geometry import Point

from cohort import HERE,DATA,ROOT,read,write,digest,read_real,local_vector,summary
from diagnose import index,assignment as original_assignment,search as original_search,difference


def covered_groups(where,tree):
    # A branch's low-budget list can have no alarms in an entire segment.
    # Keep that reference in the denominator; only its absent edges are removed.
    return {k:[(s,p) for s,p in rows if s.group in tree] for k,rows in where.items()}


def search(points,tree,where):
    return original_search(points,tree,covered_groups(where,tree))


def assignment(points,tree,where,radius):
    return original_assignment(points,tree,covered_groups(where,tree),radius)


def main():
    locked=read(HERE.parent/"scandinavia_candidate_union/blind.json")["dates"]["20240403"]
    f=DATA/"scandinavia_candidate_union/blind_20240403.npz"
    assert digest(f)==locked["blind_hash"]
    with np.load(f) as z:
        pools={k:z[k] for k in ("classic_after","cnn_after","union_after","classic_low","cnn_low","mixed_low")}
    trees={k:index(a) for k,a in pools.items()}
    refs,sites,domains,qa=read_real()
    keys=sorted(sites)
    core={k:[(s,s.xy) for s in sites[k]] for k in keys}
    anchors={}
    for arm,xy in pools.items():
        best={}
        for k,d,idx,s,_ in search(xy,trees[arm],core):
            if k not in best or d<best[k][0]:
                best[k]=d,idx,s
        anchors[arm]=best
    missing={k for k,positions in refs.items() if all(g not in trees["union_after"] or trees["union_after"][g][1].query(xy)[0]>240 for g,xy in positions.items())}
    assert len(missing)==1
    qa.update(original_missing=1,missing_with_velocity=len(missing&set(keys)),reference_multiburst=sum(len(u)>1 for u in refs.values()))
    write(HERE/"physical.json",qa)
    old=read(HERE.parent/"scandinavia_candidate_union/results_20240403.json")["scores"]
    full_where={k:[(SimpleNamespace(group=g),xy) for g,xy in row.items()] for k,row in refs.items()}
    original_all={}
    static_ids={}
    for arm,pts in pools.items():
        original_all[arm]={}
        static_ids[arm]={}
        for rad in (120,200,240):
            hits=assignment(pts,trees[arm],full_where,rad)
            original_all[arm][str(rad)]=len(hits)
            assert len(hits)==old[arm][str(rad)]["matches"]
            static_ids[arm][rad]=assignment(pts,trees[arm],core,rad)
    def compare(mode,j=0):
        where={k:[] for k in keys};ds={};outside=0
        for i,k in enumerate(keys):
            for site in sites[k]:
                if mode=="stationary":
                    v=np.zeros(2)
                elif mode=="true":
                    v=site.en
                elif mode=="reverse":
                    v=-site.en
                else:
                    v=min(sites[keys[(i+j)%len(keys)]],key=lambda p:abs(p.utc-site.utc)).en
                d=site.delta(v)
                ds[k,site.group]=d
                xy=site.project_delta(d)
                if domains[site.group].covers(Point(*xy)):
                    where[k].append((site,xy))
                else:
                    outside+=1
        out={}
        for name,pool in pools.items():
            out[name]={}
            for radius in (120,200,240):
                ids=assignment(pool,trees[name],where,radius)
                out[name][f"matched_{radius}m"]=len(ids)
                out[name][f"from_original_missing_at_{radius}m"]=len(ids&missing)
                if mode=="true":
                    out[name][f"original_34_velocity_bounds_{radius}m"]=[len(ids),min(len(refs),len(ids)+len(refs)-len(keys))]
                    previous_ids=static_ids[name][radius]
                    out[name][f"paired_{radius}m"]=dict(common=len(ids&previous_ids),new=len(ids-previous_ids),
                                                        lost=len(previous_ids-ids),neither=len(keys)-len(previous_ids|ids))
                if radius==240:
                    those_240=ids
                if mode=="stationary" and len(keys)==len(refs) and sum(map(len,sites.values()))==sum(map(len,refs.values())):
                    assert len(ids)==old[name][str(radius)]["matches"]
            nearest={}
            for k,d,idx,site,_ in search(pool,trees[name],where):
                if k not in nearest or d<nearest[k][0]:
                    nearest[k]=d,idx,site
            same=0;total=[];orig=[];along=[];cross=[];new_dist=[];matched_fixed=[];matched_same=0
            for k in keys:
                if k not in anchors[name]:
                    continue
                _,idx,s=anchors[name][k]
                o=local_vector(s,pool[idx,1:]);r=o-ds[k,s.group]
                total.append(np.linalg.norm(r));orig.append(np.linalg.norm(o))
                along.append(abs(s.along_en@r))
                cross.append(abs(np.array([-s.along_en[1],s.along_en[0]])@r))
                if k in nearest:
                    new_dist.append(nearest[k][0])
                    same+=int(idx==nearest[k][1])
                    if k in those_240:
                        matched_same+=int(idx==nearest[k][1])
                        matched_fixed.append((abs(s.along_en@o),abs(s.along_en@r),abs(np.cross(s.along_en,o)),abs(np.cross(s.along_en,r))))
            out[name].update(median_fixed_candidate_along_abs_m=float(np.median(along)),
                median_fixed_candidate_cross_abs_m=float(np.median(cross)),
                median_fixed_candidate_total_m=float(np.median(total)),nearest_same_index=same,
                median_any_candidate_m=float(np.median(new_dist)),eligible_with_candidate_in_at_least_one_same_burst=len(total),new_location_has_any_same_burst_candidate=len(new_dist),fixed_candidate_total_change=difference(np.array(total),np.array(orig)))
            paired_file=np.asarray(matched_fixed)
            if mode=="true":
                out[name]["among_physically_matched_at_240m"]=dict(n=len(matched_fixed),
                    same_nearest_original_candidate=matched_same,
                    fixed_peak_median_along_before_after_cross_before_after_m=(np.median(paired_file,axis=0).tolist() if paired_file.size else None))
        return dict(eligible_reference=len(refs),reference_with_velocity=len(keys),fully_outside=sum(not z for z in where.values()),
                    contacts_outside=outside,arms=out)
    stationary=compare("stationary")
    true=compare("true")
    reverse=compare("reverse")
    shuffled=[compare("permuted",i) for i in range(1,len(keys))]
    metrics=("matched_120m","matched_200m","matched_240m","median_fixed_candidate_total_m",
             "median_fixed_candidate_along_abs_m","median_fixed_candidate_cross_abs_m","median_any_candidate_m")
    reversed_null={}
    for name in pools:
        reversed_null[name]={k:summary([s["arms"][name][k] for s in shuffled]) for k in metrics}
    write(HERE/"physical.json",qa)
    write(HERE/"results.json",dict(original_reference_count=len(refs),usable_velocity=len(keys),
        no_velocity=len(refs)-len(keys),original_static_all_34=original_all,low_budget=locked["low"],stationary=stationary,physical=true,reverse=reverse,
        number_of_wrong_pairings=len(shuffled),permuted=reversed_null,predicted_coordinate_is_not_an_independent_label=True,
        whole_sea_precision=None,engineering_score=None))


if __name__=="__main__":
    main()


