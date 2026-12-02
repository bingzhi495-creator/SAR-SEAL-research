"""Measure same-burst wake direction and local position sensitivity on three historical publisher footprints."""
import argparse
from pathlib import Path
import os
import sys
import json

import numpy as np
from scipy.spatial import cKDTree
import shapely
from shapely.ops import unary_union

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT","E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
DATA=Path(os.environ.get("SAR_RD_DATA_ROOT","D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))
sys.path.insert(0,str(ROOT/"ueikap_wake_visibility"))
from measure import chips_from_archive

CHANNELS=("rd","focused","halfshift","edge","nyquist")


def wmedian(a,w):
    order=np.argsort(a,kind="stable")
    return float(a[order][np.searchsorted(np.cumsum(w[order]),w.sum()*.5)])


def rotation(v,ang):
    s,c=np.sin(ang),np.cos(ang)
    return v@np.array([[c,s],[-s,c]])


def area_and_quality(weights,base_area):
    area=float(weights.sum())
    ratio=area/base_area
    return dict(cells=len(weights),cell_area_km2=area*1e-6,area_fraction=ratio,
                qualified=bool(len(weights)>=20 and ratio>=.2))


def compare(power,source,controls,mask,w,base_area):
    weight=w[mask]
    result=area_and_quality(weight,base_area)
    result["channels"]={}
    if not result["qualified"]:return result
    for ch in CHANNELS:
        a=power[ch][source[mask]]
        b=np.mean(power[ch][controls[mask]],axis=1)
        db=10*np.log10(a/b)
        result["channels"][ch]=dict(median_paired_db=wmedian(db,weight),
            mean_power_ratio_db=float(10*np.log10((a@weight)/(b@weight))),
            fraction_lower=float(weight[a<b].sum()/weight.sum()))
    return result


def rank_templates(power,all_ids,common,weight,base_area,offsets,reference,angular):
    w=weight[common]
    ret=area_and_quality(w,base_area);ret["channels"]={}
    if not ret["qualified"]:return ret
    matrix=all_ids[common];best={}
    for ch,img in power.items():
        value=10*np.log10(img[matrix])
        scores=np.array([wmedian(row,w) for row in value.T])
        order=np.argsort(scores,kind="stable")
        i=order[0]
        # The prescribed ordering breaks lowest-score ties reproducibly; both original rank bounds are retained.
        rivals=(scores<scores[reference]-1e-10)
        tied=np.abs(scores-scores[reference])<=1e-10
        best[ch]=i
        out=dict(correct_minimum_rank=int(rivals.sum()+1),correct_maximum_rank=int(rivals.sum()+tied.sum()),
                 ties_for_lowest=int((abs(scores-scores[i])<=1e-10).sum()),
                 scores_relative_to_correct_db=[float(q) for q in scores-scores[reference]])
        if angular:
            out["darkest_offset_from_registered_direction_deg"]=float(min(abs(offsets[i]),360-abs(offsets[i])))
            out["correct_minus_reverse_db"]=float(scores[0]-scores[4])
        else:
            out["darkest_offset_distance_from_registered_m"]=float(np.linalg.norm(offsets[i]))
        ret["channels"][ch]=out
    x,y=best["rd"],best["focused"]
    if angular:
        diff=abs(offsets[x]-offsets[y])
        ret["rd_focused_darkest_separation_deg"]=float(min(diff,360-diff))
    else:
        ret["rd_focused_darkest_separation_m"]=float(np.linalg.norm(offsets[x]-offsets[y]))
    return ret


def score(g,chip,anchor,all_wakes):
    with np.load(g,allow_pickle=False) as data:
        xy=data["xy"].astype(float)
        valid=data["mask"].copy()
        slant=data["slant_range_m"].astype(float)
        power={k:data[k].reshape(-1).astype(float) for k in CHANNELS}
    assert xy.shape==(128,128,2) and valid.shape==slant.shape==xy.shape[:2]
    valid=valid.reshape(-1)
    flat=xy.reshape(-1,2)
    assert np.isfinite(flat).all() and max(chip["frame"].distance(shapely.Point(center)) for center in flat[[0,127,16256,16383]])<1
    for vals in power.values():assert np.all(np.isfinite(vals[valid])&(vals[valid]>0))
    slant=slant.ravel();assert np.isfinite(slant[valid]).all()
    cell_r,cell_c=np.gradient(xy,axis=(0,1))
    area=np.abs(cell_r[...,0]*cell_c[...,1]-cell_r[...,1]*cell_c[...,0]).ravel()
    dx=np.linalg.norm(cell_c,axis=-1);dy=np.linalg.norm(cell_r,axis=-1)
    diagonal=np.maximum(np.linalg.norm(cell_r+cell_c,axis=-1),np.linalg.norm(cell_r-cell_c,axis=-1)).ravel()
    max_side=float(max(dx.max(),dy.max()))
    tree=cKDTree(flat)
    def nearest(q):
        distance,ids=tree.query(q,workers=1)
        within=valid[ids]&(distance<=.5*diagonal[ids]+2.)
        shaped=np.asarray(q).reshape(-1,2)
        inside=shapely.intersects_xy(chip["frame"],shaped[:,0],shaped[:,1]).reshape(within.shape)
        return ids,within&inside
    wake=chip["wake"];o=np.array(anchor.coords[0]);centroid=np.array(wake.centroid.coords[0])
    label=shapely.intersects_xy(wake,flat[:,0],flat[:,1])
    label_xy=flat[label]
    cov=np.cov(label_xy.T,aweights=area[label]);eigen,axes=np.linalg.eigh(cov)
    tail=centroid-o
    axis_angle=np.degrees(np.arccos(np.clip(abs(axes[:,-1]@tail)/np.linalg.norm(tail),0,1)))
    any_wake=shapely.intersects_xy(all_wakes,flat[:,0],flat[:,1])
    source=np.flatnonzero(valid&label&(np.linalg.norm(flat-o,axis=1)>=240))
    assert len(source)
    w=area[source];base_area=w.sum();q=flat[source];linear=q-o
    rev,good=nearest(o-linear)
    good &= ~any_wake[rev]
    position=flat[valid];origin=position.mean(0)
    X=np.c_[position-origin,np.ones(len(position))]
    beta=np.linalg.lstsq(X,slant[valid],rcond=None)[0]
    norm=beta[:2]/np.linalg.norm(beta[:2])
    tangent=np.array([-norm[1],norm[0]])
    plus,minus=(nearest(q+v*320*tangent) for v in (1.,-1.))
    side=np.column_stack([plus[0],minus[0]])
    side_ok=plus[1]&minus[1]&~any_wake[side].any(1)
    side_admission=dict(source_centers=len(source),both_shifts_inside_measured_chip=int((plus[1]&minus[1]).sum()),
                        both_shifts_also_outside_all_authored_wakes=int(side_ok.sum()))
    residual=np.abs(slant[side]-slant[source,None])
    side_ok &= np.all(residual<=max_side,axis=1)
    side_admission["both_sides_also_meet_slant_distance"]=int(side_ok.sum())
    pair=good&side_ok
    ranges=residual[side_ok].ravel()
    metrics=dict(
        reverse=compare(power,source,rev[:,None],good,w,base_area),
        equal_range_sides=compare(power,source,side,side_ok,w,base_area),
        common_reverse=compare(power,source,rev[:,None],pair,w,base_area),
        common_sides=compare(power,source,side,pair,w,base_area))
    angles=np.arange(0,360,45)
    c=[nearest(o+rotation(linear,np.radians(a))) for a in angles]
    rotation_ranks=rank_templates(power,np.stack([v[0] for v in c],axis=1),
        np.logical_and.reduce([v[1] for v in c]),w,base_area,angles,0,True)
    if rotation_ranks["qualified"]:rotation_ranks["template_steps_deg"]=[int(a) for a in angles]
    offsets=np.array([320*(i*norm+j*tangent) for i in (-1,0,1) for j in (-1,0,1)])
    z=[nearest(q+vec) for vec in offsets]
    position_ranks=rank_templates(power,np.stack([v[0] for v in z],axis=1),
        np.logical_and.reduce([v[1] for v in z]),w,base_area,offsets,4,False)
    if position_ranks["qualified"]:position_ranks["offset_steps_range_and_tangent"]=[[i,j] for i in (-1,0,1) for j in (-1,0,1)]
    return dict(fine_grid_shape=[128,128],measured_centers=int(valid.sum()),wake_centers=int((label&valid).sum()),
        radial_240m_excluded_wake_centers=int((valid&label).sum()-len(source)),
        available_away_wake_centers=len(source),available_away_wake_area_km2=float(base_area/1e6),
        center_representation_as_percent_of_author_wake_area=float(100*area[label&valid].sum()/wake.area),
        east_west_grid_m=[float(dx.min()),float(dx.max())],north_south_grid_m=[float(dy.min()),float(dy.max())],
        source_reference_to_polygon_centroid_m=float(np.linalg.norm(centroid-o)),
        author_mask_principal_axis_aspect=float(np.sqrt(eigen[-1]/eigen[0])),
        author_mask_principal_axis_vs_anchor_centroid_acute_deg=float(axis_angle),
        slant_model_rmse_m=float(np.sqrt(np.mean((X@beta-slant[valid])**2))),
        planimetric_nearest_radius_m_max=float(.5*diagonal.max()+2),
        equal_range_max_allowed_slant_diff_m=max_side,
        equal_range_admission=side_admission,
        equal_range_side_actual_absolute_slant_diff_m=dict(n=len(ranges),
            median=float(np.median(ranges)) if len(ranges) else None,max=float(np.max(ranges)) if len(ranges) else None),
        paired=metrics,direction_8=rotation_ranks,position_9=position_ranks)


def main(data):
    folder=data/HERE.name/"private"
    chips,get_anchor=chips_from_archive(data/"channel_independent_sources")
    chart=unary_union([c["wake"] for c in chips])
    selected=[]
    for n in (1,2,3):
        grid=folder/f"{n}.npz"
        with np.load(grid,allow_pickle=False) as z:
            xy=z["xy"];center=shapely.Point(xy[63,63])
        candidates=[c for c in chips if c["frame"].covers(center)]
        # Closest center also distinguishes different publisher tiles when bounding boxes overlap.
        chosen=min(candidates,key=lambda c:c["frame"].centroid.distance(center))
        assert chosen["frame"].centroid.distance(center)<75
        selected.append(chosen)
    assert len({id(c) for c in selected})==3 and [c["wake"].area for c in selected]==sorted(c["wake"].area for c in selected)
    summary=[score(folder/f"{n}.npz",c,get_anchor(c),chart) for n,c in enumerate(selected,1)]
    major={k:0 for k in ("valid_shared_tests","rd_and_focused_both_darker_against_both","rd_alone_darker_against_both","focused_alone_darker_against_both")}
    for row in summary:
        paired=row["paired"]
        if not paired["common_reverse"]["qualified"]:continue
        major["valid_shared_tests"]+=1
        values=[all(paired[k]["channels"][c]["median_paired_db"]<0 for k in ("common_reverse","common_sides")) for c in ("rd","focused")]
        major["rd_and_focused_both_darker_against_both"]+=int(all(values))
        major["rd_alone_darker_against_both"]+=int(values[0])
        major["focused_alone_darker_against_both"]+=int(values[1])
    result=dict(historical_acquisitions=1,additional_independent_passes=0,supported_wakes=3,total_author_chips_in_matched_scenes=20,
        supplied_interpolated_anchor=True,input_to_model_training=False,blind_detection_score=None,complete_sea_precision=None,
        evidence="Single previously seen acquisition. Same published wake contour and anchor provided for all template comparisons. Adjacent cells are not independent.",
        rule="Primary sign on common eligible cells, local paired difference of dB powers, rotated forward counterpart and dual equal-range water controls.",
        primary=major,frames=summary)
    tmp=HERE/"results.part"
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8");tmp.replace(HERE/"results.json")


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--data",type=Path,default=DATA)
    main(ap.parse_args().data)

