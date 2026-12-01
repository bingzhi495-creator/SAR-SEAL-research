"""Rebuild blind peaks and known-position ranks from the identical two-dimensional grids."""
from collections import Counter,defaultdict
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from compare import ROOT,GRID,setup,case_windows,read_json,save
sys.path.insert(0,str(ROOT/"denmark_rd_blind_search"))
from search import score_grid,ring_sum
sys.path.insert(0,str(ROOT/"october_reference_scoring"))
from score import match


def two_dimensional(part):
    with np.load(GRID/str(part.group)/f"sea_{part.product.suffix}.npz",allow_pickle=False) as data:
        mask=data["mask"]
        f=data["reference"]
        rd=data["power"]
        xy=np.full((*mask.shape,2),np.nan)
        xy[mask]=data["xy"]
    valid=mask & np.isfinite(f) & np.isfinite(rd) & (f>0) & (rd>0)
    count=ring_sum(valid.astype(np.int32))
    core=ndimage.binary_erosion(valid,np.ones((3,3))) & (count>=100)
    native_indices=np.argwhere(mask)
    tree=cKDTree(xy[mask])
    distances,idx=tree.query(part.xy)
    assert max(distances)==0
    rc=native_indices[idx]
    assert np.array_equal(f[tuple(rc.T)],part.power)
    assert np.array_equal(xy[tuple(rc.T)],part.xy)
    out={"xy":xy,"rc":rc,"core":core,"f":f}
    aggregate={}
    for name,arr in (("focused",f),("rd",rd)):
        z=score_grid(arr,valid,core,count)
        raw=np.where(valid,arr,-np.inf)
        l=np.zeros(arr.shape)
        l[valid]=10*np.log10(arr[valid])
        local_contrast=np.where(core,l-ring_sum(l)/np.maximum(count,1),-np.inf)
        masks={
          "raw3":core & (raw==ndimage.maximum_filter(raw,3,mode="constant",cval=-np.inf)),
          "positive_log_contrast3":core & (local_contrast>0) &
                  (local_contrast==ndimage.maximum_filter(local_contrast,3,mode="constant",cval=-np.inf)),
          "positive_z":core & (z>0),
          "z3":core & (z>0) & (z==ndimage.maximum_filter(z,3,mode="constant",cval=-np.inf)),
        }
        if name=="focused":
            out.update(z=z,local_contrast=local_contrast,raw3=masks["raw3"],z3=masks["z3"],valid=valid)
        for stage,m in masks.items():
            aggregate[name,stage]=xy[m]
    return out,aggregate


def direct_z_window(a,mask,r,c):
    y=np.arange(max(0,r-6),min(a.shape[0],r+7))
    x=np.arange(max(0,c-6),min(a.shape[1],c+7))
    use=mask[np.ix_(y,x)] & ((abs(y-r)[:,None]>2) | (abs(x-c)[None,:]>2))
    background=10*np.log10(a[np.ix_(y,x)][use])
    return (10*np.log10(a[r,c])-background.mean())/background.std()


def main():
    _,refs,products,parts=setup()
    cases,exclusions=case_windows(refs,products,parts)
    assert len(cases)==14 and not exclusions
    grids={}; all_xy=defaultdict(list); total_core=0
    for key,part in parts.items():
        grid,stages=two_dimensional(part)
        grids[key]=grid;total_core+=int(grid["core"].sum())
        for name,coords in stages.items():
            if len(coords):
                all_xy[name].append(np.column_stack((np.full(len(coords),part.group),coords)))
    assert total_core==455333
    reach={};pack={};prior=read_json(ROOT/"october_candidate_coverage/coverage.json")
    for (channel,stage),segments in all_xy.items():
        arr=np.concatenate(segments)
        pack[channel,stage]={}
        edges=[]
        for g in set(arr[:,0]):
            pts=arr[arr[:,0]==g]
            tree=cKDTree(pts[:,1:]);pack[channel,stage][g]=tree
            selected=set()
            for by in refs.values():
                if g in by:
                    selected.update(tree.query_ball_point(by[g],240))
            if selected:edges.append(pts[sorted(selected)])
        hits={}
        for r in (120,240):
            hits[str(r)]=match(np.concatenate(edges) if edges else np.empty((0,3)),refs,r)[0]
        reach[channel+"_"+stage]=dict(all_cells=len(arr),matches=hits)
        if stage=="z3":
            old=prior["methods"][channel]["all_positive_local_peaks_before_suppression"]
            assert old["reports"]==len(arr) and old["reference_matches"]==hits

    pstats=defaultdict(list);overlaps=Counter();target_selected=Counter();max_z_error=0
    for ident,loc,part,target,controls in cases:
        g=grids[part.group,part.product.suffix]
        def rescore(ids):
            rc=g["rc"][ids]
            r,c=rc.T
            f=g["f"][r,c]
            z=g["z"][r[:9],c[:9]]
            core=g["core"][r[:9],c[:9]]
            return dict(peak_ratio=10*np.log10(max(f[:9])/np.median(f[9:])),
                        max_per_cell_log_contrast=float(g["local_contrast"][r[:9],c[:9]].max()),
                        max_z=float(z.max()),target_own_core=int(core.sum()),
                        ring_own_core=int(g["core"][r[9:],c[9:]].sum()),
                        any_raw3=bool(g["raw3"][r[:9],c[:9]].any()),
                        any_z3=bool(g["z3"][r[:9],c[:9]].any()))
        pos=rescore(target);neg=[rescore(idx) for idx in controls]
        for key in ("peak_ratio","max_per_cell_log_contrast","max_z"):
            c=np.array([q[key] for q in neg]);v=pos[key]
            pstats[key].append(((np.count_nonzero(c<v)+.5*np.count_nonzero(c==v))/len(c),
                                (1+np.count_nonzero(c>=v))/(1+len(c)),v,np.median(c)))
        for k in ("any_raw3","any_z3"):
            target_selected[k]+=int(pos[k])
        for label,vals in (("case",[pos]),("controls",neg)):
            target_selected[label+"_target_cells_outside_own_raster_core"]+=sum(9-q["target_own_core"] for q in vals)
            target_selected[label+"_ring_cells_outside_own_raster_core"]+=sum(48-q["ring_own_core"] for q in vals)
        rc=g["rc"][target[:9]]
        for r,c in rc:
            if g["core"][r,c]:
                max_z_error=max(max_z_error,abs(direct_z_window(g["f"],g["valid"],r,c)-g["z"][r,c]))
        positive_near=min(pack["focused","z3"][group].query(pt)[0] for group,pt in refs[ident].items())<=240
        raw_near=min(pack["focused","raw3"][group].query(pt)[0] for group,pt in refs[ident].items())<=240
        overlaps[f"raw_{int(raw_near)}_z_{int(positive_near)}"]+=1
        if not positive_near:
            d=min(pack["focused","z3"][group].query(pt)[0] for group,pt in refs[ident].items())
            pstats["min_distance_if_z3_outside"].append(float(d))
        rr,cc=rc[np.argmax(g["z"][tuple(rc.T)])]
        strongest=g["z"][rr,cc]
        neighbors=g["z"][rr-1:rr+2,cc-1:cc+2]
        if not positive_near:
            target_selected["miss_z_strongest_selected_positive"]+=int(strongest>0)
            target_selected["miss_z_strongest_in9_has_larger_3x3_neighbor"]+=int(neighbors.max()>strongest)
    summary={}
    for name in ("peak_ratio","max_per_cell_log_contrast","max_z"):
        rank,tail,vs,neg=np.array(pstats[name]).T
        summary[name]=dict(at_p_le_05=int((tail<=.05).sum()),mean_rank_percent=float(rank.mean()*100),
                           median_rank_percent=float(np.median(rank)*100),case_median=float(np.median(vs)),
                           matched_background_median=float(np.median(neg)))
    assert max_z_error<2e-6
    assert summary["peak_ratio"]["at_p_le_05"]==read_json(ROOT/"october_focus_scale/results.json")["channels"]["frozen_peak"]["at_p_upper_le_05"]
    d=pstats["min_distance_if_z3_outside"]
    save("grid_crosscheck.json",dict(evaluable=len(cases),all_registered_searched_centres=total_core,
          exact_flattened_to_2d_intensity_and_coordinates=True,
          max_absolute_original_vs_independent_log_ring_z_error_126_target_cells=max_z_error,
          same_grid_candidates=reach,same_9_and_48_cells=summary,
          within_240m_raw_and_standardized_local_peaks=dict(overlaps),selected_target_cells=target_selected,
          missing_240m_nearest_standardized_peak_distance_m_quantiles=np.percentile(d,[0,50,100]).tolist() if d else [],
          aggregate_only=True))


if __name__=="__main__":
    main()
