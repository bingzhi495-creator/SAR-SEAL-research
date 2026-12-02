"""Compare scores from distinct pulse bursts on overlapping historical sea strips."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import shapely

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"candidate_suppression_scale"))
import external as ex

WORK = ex.DATA/HERE.name
DAYS = ("20240403","20241026")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    out=path.with_suffix(".tmp")
    out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
    out.replace(path)


def quantiles(values):
    a=np.asarray(values)
    return None if a.size==0 else dict(min=float(a.min()),median=float(np.median(a)),p95=float(np.percentile(a,95)),max=float(a.max()))


def group_data(day):
    meta, directory = ex.domain(day)
    domains_folder = ex.PROJECT/"denmark_rd_blind_search/private/new" if day==DAYS[0] else directory
    groups={}
    for entry in meta["parts"]:
        g=entry["group"]
        coordinates, scores=[],[]
        for part in entry["parts"]:
            suffix=f"{g}_12_{part['part']}" if day==DAYS[0] else part["suffix"]
            with np.load(directory/str(g)/f"sea_{suffix}.npz",allow_pickle=False) as z:
                mask, p, focus=z["mask"],z["power"],z["reference"]
                xy=np.full((*mask.shape,2),np.nan)
                xy[mask]=z["xy"]
            valid=mask & np.isfinite(p) & (p>0) & np.isfinite(focus) & (focus>0)
            n=ex.ring_sum(valid.astype(np.int32))
            core=ndimage.binary_erosion(valid,structure=np.ones((3,3))) & (n>=100)
            assert int(core.sum())==part["searched_cells"]
            zmap=ex.score_grid(p,valid,core,n)
            finite=core & np.isfinite(zmap)
            coordinates.append(xy[finite]); scores.append(zmap[finite])
        xy=np.concatenate(coordinates)
        zs=np.concatenate(scores)
        polygon=shapely.from_wkb((domains_folder/f"domain_{g}.wkb").read_bytes())
        shapely.prepare(polygon)
        assert shapely.intersects_xy(polygon,*xy.T).all()
        if day==DAYS[0]:
            inst=directory/str(g)/"timing.json"
        else:
            sig=ex.DATA/"october_echo_intake/private"
            inst=(sig if g==1 else sig/"groups"/str(g))/"timing.json"
        packets=ex.read(inst)
        times=np.array([p["coarse_time"]+p["fine_time"] for p in packets])
        assert len(times)==1410 and (np.diff(times)>0).all()
        groups[g]=dict(xy=xy,z=zs,tree=cKDTree(xy),poly=polygon,start=times[0],end=times[-1])
    return meta,groups


def lattice(poly):
    if poly.is_empty or poly.area==0:
        return np.empty((0,2))
    xmin,ymin,xmax,ymax=poly.bounds
    x=np.arange(np.ceil(xmin/480),np.floor(xmax/480)+1)*480
    y=np.arange(np.ceil(ymin/480),np.floor(ymax/480)+1)*480
    grid=np.stack(np.meshgrid(x,y),-1).reshape(-1,2)
    return grid[shapely.intersects_xy(poly,*grid.T)]


def observe(data, pos):
    """Columns: peak score, nearest cell distance/x/y, peak x/y, local cell count."""
    out=np.full((len(pos),7),np.nan)
    if len(pos)==0:
        return out
    nearest,index=data["tree"].query(pos)
    admissible=np.where((nearest<=90) & shapely.intersects_xy(data["poly"],*pos.T))[0]
    neighbors=data["tree"].query_ball_point(pos[admissible],200)
    for i, indices in zip(admissible,neighbors):
        # Reproducible tie handling across parts; no score determines admission.
        ids=np.sort(indices)
        peak=ids[np.argmax(data["z"][ids])]
        out[i]=[data["z"][peak],nearest[i],*data["xy"][index[i]],*data["xy"][peak],len(ids)]
    return out


def correlation(a,b):
    if len(a)<2 or min(np.ptp(a),np.ptp(b))==0:
        return None
    return float(spearmanr(a,b).statistic)


def pair_summary(a,b):
    return dict(cells=len(a),z_spearman=correlation(a[:,0],b[:,0]),
        early_z4=int((a[:,0]>=4).sum()),late_z4=int((b[:,0]>=4).sum()),
        both_z4=int(((a[:,0]>=4)&(b[:,0]>=4)).sum()),
        nearest_cell_separation_m=quantiles(np.linalg.norm(a[:,2:4]-b[:,2:4],axis=1)),
        peak_separation_m=quantiles(np.linalg.norm(a[:,4:6]-b[:,4:6],axis=1)))


def freeze(day):
    WORK.mkdir(exist_ok=True,parents=True)
    meta,groups=group_data(day)
    store, details, all_a, all_b, shuffled = {},[],[],[],[]
    geometries={g:v["poly"] for g,v in groups.items()}
    exclusive_counts=[]
    for g,v in groups.items():
        only=v["poly"].difference(shapely.union_all([p for k,p in geometries.items() if k!=g]))
        pos=lattice(only)
        obs=observe(v,pos)
        good=np.isfinite(obs[:,0])
        store[f"u_{g}"]=np.column_stack([pos[good],obs[good]])
        exclusive_counts.append(int(good.sum()))
    for a,b in combinations(groups,2):
        poly=geometries[a].intersection(geometries[b])
        if poly.area<=0:
            continue
        first,second=groups[a],groups[b]
        gap=float(second["start"]-first["end"])
        assert gap>0
        pos=lattice(poly)
        left,right=observe(first,pos),observe(second,pos)
        good=np.isfinite(left[:,0])&np.isfinite(right[:,0])
        pos,left,right=pos[good],left[good],right[good]
        assert len(pos)>1
        wrong=np.roll(right,len(right)//2,axis=0)
        store[f"p_{a}_{b}"]=np.column_stack([pos,left,right])
        details.append(dict(groups=[a,b],area_km2=poly.area/1e6,eligible_centres=len(pos),
            nonoverlapping_pulse_gap_s=gap,midpoint_gap_s=float((second["start"]+second["end"]-first["start"]-first["end"])/2),
            correct=pair_summary(left,right),displaced_second=dict(z_spearman=correlation(left[:,0],wrong[:,0]),
                both_z4=int(((left[:,0]>=4)&(wrong[:,0]>=4)).sum()))))
        all_a.append(left);all_b.append(right);shuffled.append(wrong)
    a,b,wrong=map(np.concatenate,(all_a,all_b,shuffled))
    path=WORK/f"atlas_{day}.npz"
    np.savez_compressed(path,**store)
    out=dict(day=day,former_reference_cohort_used=False,groups=len(groups),duplicate_area_km2=sum(v["area_km2"] for v in details),
        common_cells=len(a),single_burst_cells=sum(exclusive_counts),metric_crs=meta.get("source_crs","EPSG:32633"),
        pairs=details,pooled=pair_summary(a,b),pooled_shifted_second=dict(z_spearman=correlation(a[:,0],wrong[:,0]),
            both_z4=int(((a[:,0]>=4)&(wrong[:,0]>=4)).sum())),local_blind_atlas_sha256=digest(path))
    old=ex.read(HERE.parent/"interburst_coverage_audit/coverage.json")["dates"][day]
    assert abs(old["area_at_least_two_distinct_bursts_km2"]-out["duplicate_area_km2"])<1e-6
    write(HERE/f"blind_{day}.json",out)


def stable_order(points, seed):
    # Sorting these digests does not inspect power, identities or coordinates of vessels.
    prefix=seed.encode("ascii")
    return np.argsort([hashlib.sha256(prefix+np.asarray(p,dtype="<f8").tobytes()).digest().hex() for p in points],
                      kind="stable")


def excluded(points, reference_tree):
    return reference_tree.query(points)[0] >= 600


def independent_indices(l,r,seed):
    # Choose each point once. The two exclusive sites in each pair must be separated.
    first=stable_order(l[:,:2],seed+"-first")
    other=list(stable_order(r[:,:2],seed+"-second"))
    pairs=[]
    for i in first:
        j=next((k for k,n in enumerate(other) if np.linalg.norm(l[i,:2]-r[n,:2])>=2400),None)
        if j is None:
            continue
        pairs.append((i,other.pop(j)))
        if len(pairs)==64:break
    return np.asarray(pairs,dtype=int).reshape(-1,2)


def score(day):
    # Each date's source allowance is unlocked only after *both* radar atlases exist.
    for d in DAYS:
        reg=ex.read(HERE/f"blind_{d}.json")
        assert not reg["former_reference_cohort_used"] and digest(WORK/f"atlas_{d}.npz")==reg["local_blind_atlas_sha256"]
    refs=ex.ordinary_references(day)   # anonymized public historical contacts in memory only
    old=ex.read(HERE.parent/"scandinavia_candidate_union"/f"results_{day}.json")
    assert len(refs)==old["reference_count"] and sum(map(len,refs.values()))==old["vessel_burst_pairs"]
    _,groups=group_data(day)
    ref_tree=cKDTree(np.array([xy for book in refs.values() for xy in book.values()]))
    repeated=[book for book in refs.values() if len(book)>1]
    exposures=[]
    # Pools can be reused across separate reference cases; comparisons are paired within each case.
    with np.load(WORK/f"atlas_{day}.npz",allow_pickle=False) as atlas:
        for book in repeated:
            a,b=sorted(book,key=lambda g:groups[g]["start"])[:2]
            pos_a,pos_b=np.asarray(book[a]),np.asarray(book[b])
            mid=(pos_a+pos_b)/2
            first=observe(groups[a],np.array([mid,pos_a]))
            second=observe(groups[b],np.array([mid,pos_b]))
            one=dict(report_displacement=float(np.linalg.norm(pos_a-pos_b)),eligible=np.isfinite(first[:,0])&np.isfinite(second[:,0]))
            one["ship_look"]=np.column_stack((first[:,0],second[:,0]))
            one["peak_separation"]=np.linalg.norm(first[:,4:6]-second[:,4:6],axis=1)
            one["control"]=None
            if one["eligible"][0] and f"p_{a}_{b}" in atlas:
                common=atlas[f"p_{a}_{b}"]
                common=common[excluded(common[:,:2],ref_tree)]
                left=atlas[f"u_{a}"]; left=left[excluded(left[:,:2],ref_tree)]
                right=atlas[f"u_{b}"]; right=right[excluded(right[:,:2],ref_tree)]
                seed=f"paired-burst-v1-{day}-{a}-{b}"
                shuffled=stable_order(common[:,:2],seed)
                matched=shuffled[np.argsort(np.abs(common[shuffled,2]-first[0,0]),kind="stable")]
                separated=independent_indices(left,right,seed)
                n=min(64,len(common),len(separated))
                separated=separated[:n]
                one["control"]={
                    "same_site":common[shuffled[:n]][:,[2,9]],
                    "first_score_matched":common[matched[:n]][:,[2,9]],
                    "nonoverlap":np.column_stack((left[separated[:,0],2],right[separated[:,1],2]))}
            exposures.append(one)
    def reference_summary(i):
        keep=[q for q in exposures if q["eligible"][i]]
        if not keep:return dict(eligible=0)
        arr=np.array([q["ship_look"][i] for q in keep])
        return dict(eligible=len(keep),first_z4=int((arr[:,0]>=4).sum()),second_z4=int((arr[:,1]>=4).sum()),
            both_z4=int((arr.min(1)>=4).sum()),both_positive=int((arr.min(1)>0).sum()),
            mean_z_first=float(arr[:,0].mean()),mean_z_second=float(arr[:,1].mean()),mean_pair_minimum=float(arr.min(1).mean()),
            median_peak_to_peak_separation_m=float(np.median([q["peak_separation"][i] for q in keep])))
    comparisons={}
    kept=[q for q in exposures if q["control"] is not None and len(q["control"]["same_site"])>0]
    for label in ("same_site","first_score_matched","nonoverlap"):
        first_pct=[];min_pct=[];second_pct=[]; ns=[];both=[];errors=[]
        for q in kept:
            pool=q["control"][label]
            i,j=q["ship_look"][0]
            def pct(col,truth):
                return float(np.mean((col < truth).astype(float)+.5*(col==truth)))
            first_pct.append(pct(pool[:,0],i));second_pct.append(pct(pool[:,1],j))
            min_pct.append(pct(pool.min(axis=1),min(i,j)))
            both.append(int((pool.min(axis=1)>=4).sum()))
            errors.extend(np.abs(pool[:,0]-i));ns.append(len(pool))
        comparisons[label]=dict(qualified_comparisons=len(kept),total_controls=sum(ns),counts_per_reference=sorted(ns),
            total_two_look_z4=sum(both), mean_reference_percentile_first=float(np.mean(first_pct)) if first_pct else None,
            mean_reference_percentile_second=float(np.mean(second_pct)) if second_pct else None,
            mean_reference_percentile_pair_min=float(np.mean(min_pct)) if min_pct else None,
            references_above_control_median_by_pair_min=int((np.array(min_pct)>.5).sum()),
            references_above_control_95th_by_pair_min=int((np.array(min_pct)>.95).sum()),
            absolute_first_score_gap=quantiles(errors))
    out=dict(date=day,all_historical_references=len(refs),reference_burst_contacts=sum(map(len,refs.values())),
        repeated_references=len(repeated), references_with_more_than_two=int(sum(len(r)>2 for r in repeated)),
        stationary_midpoint=reference_summary(0), two_own_times=reference_summary(1),
        median_reported_displacement_between_burst_times_m=float(np.median([q["report_displacement"] for q in exposures])) if exposures else None,
        control_comparisons=comparisons,targets_selected_by_score=False, true_precision=None,true_false_alarm_density=None)
    write(HERE/f"results_{day}.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["freeze","score"])
    p.add_argument("day",choices=DAYS)
    args=p.parse_args()
    (freeze if args.stage=="freeze" else score)(args.day)
