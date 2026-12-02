"""Independent audit of the historical sea grids, fixed rankings and aggregate associations."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix,csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from shapely import from_wkb
from shapely.geometry import Polygon,Point
from shapely.ops import unary_union
import torch

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT","E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
DATA=Path(os.environ.get("SAR_RD_DATA_ROOT","D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))
CACHE=DATA/HERE.name/"private"
PREVIOUS=DATA/"october_independent_pass/private"
MAJOR=("original_85","matched_power64","coherent128","inverse128")
OTHER=("focused","coherent64","fixed_range128")
RING=np.ones((13,13),dtype=int)
RING[4:9,4:9]=0


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def row_strips(xy,core):
    # Rebuild the area with one closed polygon per contiguous horizontal run
    # instead of a polygon for every cell.
    corner=(xy[:-1,:-1]+xy[1:,:-1]+xy[:-1,1:]+xy[1:,1:])*.25
    polygons=[]
    for r,line in enumerate(core):
        breaks=np.flatnonzero(np.diff(np.r_[False,line,False].astype("i1")))
        for start,stop in breaks.reshape(-1,2):
            top=corner[r-1,start-1:stop]
            lower=corner[r,start-1:stop][::-1]
            polygons.append(Polygon(np.concatenate((top,lower))))
    return unary_union(polygons)


def local_z(power,valid,core,count):
    db=np.zeros(valid.shape,float)
    db[valid]=10*np.log10(power[valid])
    db[valid]-=np.median(db[valid])
    mean=ndimage.correlate(db,RING,mode="constant")/np.maximum(count,1)
    second=ndimage.correlate(db**2,RING,mode="constant")/np.maximum(count,1)
    out=np.full(valid.shape,-np.inf)
    var=second[core]-mean[core]**2
    assert np.all(var>1e-12)
    out[core]=(db[core]-mean[core])/np.sqrt(var)
    return out


def cnn(power,core,nets):
    r,c=np.nonzero(core)
    windows=np.lib.stride_tricks.sliding_window_view(power,(3,3))
    field=np.full(core.shape,-np.inf)
    err=0.
    with torch.inference_mode():
        for off in range(0,len(r),16384):
            rr,cc=r[off:off+16384],c[off:off+16384]
            d=10*np.log10(windows[rr-1,cc-1].astype(float))
            x=(np.clip(d-np.median(d,axis=(1,2),keepdims=True),-12,12)/12).astype("f4")
            outputs=[torch.sigmoid(net(torch.from_numpy(x[:,None])).flatten()).numpy() for net in nets]
            field[rr,cc]=np.mean(outputs,axis=0)
            # Hand evaluate all nine pixels and eight filters in double
            # precision on regular samples across every batch.
            for net,expected in zip(nets,outputs):
                xs=x[::29].reshape(-1,9).astype(float)
                coef=net[0].weight.detach().numpy().reshape(8,9).astype(float)
                b=net[0].bias.detach().numpy().astype(float)
                fc=net[3].weight.detach().numpy().reshape(8).astype(float)
                fcb=net[3].bias.detach().numpy().item()
                prob=1/(1+np.exp(-np.maximum(0,xs@coef.T+b)@fc-fcb))
                err=max(err,float(np.max(abs(prob-expected[::29]))))
    assert err<3e-7
    return field,err


def local_candidates(scores,core,xy,g,pi,classic):
    keep=core & (scores==ndimage.maximum_filter(scores,3,mode="constant",cval=-np.inf))
    if classic:keep &= scores>0
    rr,cc=np.nonzero(keep)
    return np.c_[np.full(len(rr),g),np.full(len(rr),pi),rr,cc,scores[rr,cc],xy[rr,cc]]


def independent_nms(pts):
    order=np.lexsort((pts[:,3],pts[:,2],pts[:,1],pts[:,0],-pts[:,4]))
    rows=pts[order]
    pairs=cKDTree(rows[:,5:7]).query_pairs(240,output_type="ndarray")
    # Sorted row index is the priority. Only a lower-priority neighbor can
    # be suppressed by a retained higher-priority vertex.
    a,b=pairs.T
    neighbors=coo_matrix((np.ones(len(a),dtype="u1"),(a,b)),shape=(len(rows),len(rows))).tocsr()
    keep=np.ones(len(rows),dtype=bool)
    for i in range(len(keep)):
        if keep[i]:
            keep[neighbors.indices[neighbors.indptr[i]:neighbors.indptr[i+1]]]=False
    return rows[keep][:,[0,4,5,6]]


def score_fields(blind,nets):
    parts=0;nm=0;max_error=0.;max_corr_error=0.
    pools=defaultdict(list);alternative=defaultdict(list);polys={};total=0;oldtotal=0;groups=[];raw_order=defaultdict(int);max_surface=0.
    sys.path.insert(0,str(ROOT/"denmark_rd_blind_search"))
    from search import score_grid
    for gstr,sha in blind["domain_sha256"].items():
        g=int(gstr);manifest=read(HERE/f"group_{g}.json")
        assert manifest["fixed_indices"]==[14,28,42,56,70] and manifest["recorded_pulses"]==1410
        wkb=CACHE/f"domain_{g}.wkb"
        assert digest(wkb)==sha
        segments=[];sumcore=0
        for pi,suffix in enumerate(sorted(manifest["images"])):
            parts+=1
            with np.load(CACHE/str(g)/f"fields_{suffix}.npz") as cur,np.load(PREVIOUS/str(g)/f"sea_{suffix}.npz") as old:
                mask,core,om=cur["mask"],cur["core"],old["mask"]
                xy=np.full((*om.shape,2),np.nan)
                xy[om]=old["xy"]
                np.testing.assert_array_equal(cur["xy"],xy[mask])
                assert np.all(~mask|om)
                common=np.logical_and.reduce([np.isfinite(cur[k])&(cur[k]>0) for k in (*MAJOR,*OTHER)])
                np.testing.assert_array_equal(mask,common)
                np.testing.assert_array_equal(cur["original_85"][mask],old["power"][mask])
                np.testing.assert_array_equal(cur["focused"][mask],old["reference"][mask])
                count=ndimage.correlate(mask.astype("i4"),RING,mode="constant")
                expected=ndimage.minimum_filter(mask.astype("i4"),3,mode="constant").astype(bool)&(count>=100)
                np.testing.assert_array_equal(core,expected)
                oldcore=ndimage.minimum_filter(om.astype("i4"),3,mode="constant").astype(bool)&(ndimage.correlate(om.astype("i4"),RING,mode="constant")>=100)
                row=manifest["images"][suffix]
                assert core.sum()==row["core"] and oldcore.sum()==row["old_core"] and mask.sum()==row["common"]
                oldtotal+=int(oldcore.sum());sumcore+=int(core.sum())
                region=row_strips(xy,core)
                assert abs(region.area/1e6-row["area_km2"])<1e-6
                segments.append(region)
                focus=local_z(cur["focused"],mask,core,count)
                measured={}
                for name in (*MAJOR,*OTHER):
                    img=cur[name]
                    z=focus if name=="focused" else local_z(img,mask,core,count)
                    # The direct ring filter can round a mathematical tie differently
                    # across adjacent, duplicated GRD footprints. Audit both arithmetic orders.
                    native=score_grid(img,mask,core,count)
                    max_surface=max(max_surface,float(np.max(abs(native[core]-z[core]))))
                    pools["z_"+name].append(local_candidates(native,core,xy,g,pi,True))
                    alternative["z_"+name].append(local_candidates(z,core,xy,g,pi,True))
                    if name!="focused":
                        rho=spearmanr(z[core],focus[core]).statistic
                        energy=spearmanr(img[core],cur["focused"][core]).statistic
                        max_corr_error=max(max_corr_error,abs(rho-row["correlation"][name]["local_contrast"]),
                                           abs(energy-row["correlation"][name]["intensity"]))
                        measured[name]=rho,energy
                    if name in MAJOR:
                        field,e=cnn(img,core,nets)
                        max_error=max(max_error,e)
                        pools["sea_background_"+name].append(local_candidates(field,core,xy,g,pi,False))
                for i,kind in enumerate(("local_contrast","intensity")):
                    raw_order[kind+"_coherent128_gt_inverse128"]+=int(measured["coherent128"][i]>measured["inverse128"][i])
                    raw_order[kind+"_coherent128_gt_matched_power64"]+=int(measured["coherent128"][i]>measured["matched_power64"][i])
                    raw_order[kind+"_original85_gt_coherent128"]+=int(measured["original_85"][i]>measured["coherent128"][i])
        area=unary_union(segments)
        xor=area.symmetric_difference(from_wkb(wkb.read_bytes())).area/1e6
        assert xor<1e-6 and sumcore==blind["scoreable_by_group"][gstr]
        polys[g]=area;total+=sumcore
        groups.append(dict(group=g,new_cells=sumcore,domain_xor_km2=xor))
    area=unary_union(list(polys.values())).area/1e6
    assert total==blind["scoreable_interior_centers"] and np.isclose(area,blind["effective_common_footprint_km2"],rtol=0,atol=1e-6)
    assert (int(area//100),int(area//20))==(56,280) and max_corr_error<1e-6
    assert digest(CACHE/"blind.npz")==blind["private_coordinates_sha256"]
    rows=0;err=0.;direct_order_notes={}
    with np.load(CACHE/"blind.npz") as runs:
        for arm,parts_ in pools.items():
            raw=np.vstack(parts_)
            kept=independent_nms(raw)
            alt=independent_nms(np.vstack(alternative[arm])) if arm in alternative else None
            spec=blind["arms"][arm]
            assert len(raw)==spec["local_peaks"] and len(kept)==spec["distinct_after_240m"]
            for rule,n in (("low56",56),("medium280",280),("fixed_cutoff",None)):
                points=kept[:n] if n else kept[kept[:,1]>=spec["threshold"]]
                old=runs[arm+"__"+rule]
                np.testing.assert_array_equal(points[:,[0,2,3]],old[:,[0,2,3]],err_msg=arm+"__"+rule)
                if alt is not None:
                    alt_selection=alt[:n] if n else alt[alt[:,1]>=spec["threshold"]]
                    assert len(alt_selection)==len(old)
                    different=np.any(alt_selection[:,[0,2,3]]!=old[:,[0,2,3]],axis=1)
                    if different.any():
                        direct_order_notes[arm+"__"+rule]=dict(different_ordered_rows=int(different.sum()),
                                 max_score_difference_same_rank=float(np.max(abs(alt_selection[different,1]-old[different,1]))),
                                 coordinate_set_changed=len(set(map(tuple,alt_selection[:,2:4]))-set(map(tuple,old[:,2:4]))))
                err=max(err,float(np.max(np.abs(points[:,1]-old[:,1]))) if len(old) else 0.)
                assert len(old)==spec["evaluations"][rule]
                assert not cKDTree(points[:,2:4]).query_pairs(240)
                rows+=len(points)
    assert err<1e-6 and max_surface<1e-6
    return polys,dict(groups=groups,slices=parts,core_cells=total,old_core_cells=oldtotal,
             union_area_km2=area,deduplicated_union_loss_km2=read(ROOT/"october_independent_pass/domain.json")["combined_exposure_km2"]-area,
             actual_budgets=[int(area//100),int(area//20)],all_scoring_surfaces=len(pools),
             ranked_workpoints=len(pools)*3,exact_spatial_and_order_rows=rows,maximum_saved_score_abs_difference=err,
             direct_ring_filter_max_all_cell_difference=max_surface,direct_unrounded_z_order_notes=direct_order_notes,
             direct_numpy_cnn_max_probability_error=max_error,max_spearman_error=max_corr_error,
             slice_correlation_order=dict(raw_order))



def pair_counts(points,refs,radius):
    ids=sorted(refs)
    if not ids or not len(points):
        return 0,None
    # Sparse edges built by tree, followed by an independent rectangular
    # assignment that maximizes cardinality before minimizing metric distance.
    trees={}
    for g in np.unique(points[:,0]):
        ix=np.flatnonzero(points[:,0]==g)
        trees[g]=(ix,cKDTree(points[ix,1:]))
    edges={}
    for i,key in enumerate(ids):
        for g,xy in refs[key].items():
            if g not in trees:continue
            ix,tree=trees[g]
            for row in ix[tree.query_ball_point(xy,radius)]:
                edges[i,int(row)]=np.linalg.norm(xy-points[row,1:])
    used=sorted({j for _,j in edges})
    n=len(ids);m=len(used);columns={v:k for k,v in enumerate(used)}
    cost=np.full((n,m+n),2.*(n+1)*radius)
    cost[:,m:]=(n+1)*radius
    for (i,j),dist in edges.items():
        cost[i,columns[j]]=dist
    r,c=linear_sum_assignment(cost)
    good=c<m
    # Independent sparse maximum matching checks all cardinalities including zero.
    graph=csr_matrix(cost[:,:m]<=radius)
    assert sum(good)==np.count_nonzero(maximum_bipartite_matching(graph,perm_type="column")>=0)
    return int(np.sum(good)),float(np.median(cost[r[good],c[good]])) if np.any(good) else None


def observed_phase(sites):
    # Five hypotheses per contact on the measured window, independent
    # time derivative and a local azimuthal-equidistant ellipsoid projector.
    import importlib.util
    from pyproj import Transformer
    sys.path.insert(0,str(HERE.parent/"observed_motion_phase"))
    spec=importlib.util.spec_from_file_location("audited_observed_phase",HERE.parent/"observed_motion_phase/measure.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from physical import C,EPOCH,GPS_AT_REF,G2X
    peak_delay=0.;peak_rate=0.;trace_error=0.;relative_error=0.;relative_hypotheses=0.;returned=0;zero=0.;t_by_group={}
    for observations in sites.values():
        for site in observations:
            g=site.group
            if g not in t_by_group:
                base=DATA/"october_echo_intake/private"
                if g!=1:base=base/"groups"/str(g)
                hdr=read(base/"timing.json")
                t_by_group[g]=np.array([p["coarse_time"]+p["fine_time"]-GPS_AT_REF for p in hdr])
            t=t_by_group[g][[0,len(t_by_group[g])//2,-1]]
            relative=t-(site.utc-EPOCH.timestamp())
            fwd=Transformer.from_crs(f"+proj=aeqd +lat_0={site.ll[1]:.14f} +lon_0={site.ll[0]:.14f} +ellps=WGS84 +units=m",4326,always_xy=True)
            def metric(delta,v,offset):
                off=np.asarray(offset)
                pos=delta.reshape(1,2)+off[:,None]*v
                lon,lat=fwd.transform(pos[:,0],pos[:,1])
                surface=np.stack(G2X.transform(lon,lat,np.zeros_like(lon)),axis=1)
                distance=np.zeros(len(off))
                for origin in site.times:
                    distance+=np.linalg.norm(site.orbit(origin+off)-surface,axis=1)
                return distance
            def anchor(d,v):
                h=.025
                a=metric(d,v,np.array([-2*h,-h,0.,h,2*h]))
                return a[2],(a[0]-8*a[1]+8*a[3]-a[4])/(12*h)
            velocity=np.asarray(site.en);base_d,base_v=anchor(np.zeros(2),velocity)
            all_traces,_=mod.rates(site,t)
            differences={}
            for name,v in (("historical",velocity),("static",np.zeros(2)),("opposite",-velocity),
                           ("rotate_left",np.array([-velocity[1],velocity[0]])),
                           ("rotate_right",np.array([velocity[1],-velocity[0]]))):
                origin,_=mod.candidate_positions(site,v)
                dd,vv=anchor(origin,v)
                peak_delay=max(peak_delay,abs(dd-base_d))
                peak_rate=max(peak_rate,abs(vv-base_v))
                explicit=metric(origin,v,relative)
                residual=explicit-C*all_traces[name]
                differences[name]=residual
                trace_error=max(trace_error,float(np.max(np.abs(residual))))
                relative_error=max(relative_error,float(np.ptp(residual)))
                if name=="historical":zero=max(zero,float(np.linalg.norm(origin)))
                returned+=1
            for residual in differences.values():
                relative_hypotheses=max(relative_hypotheses,float(np.ptp(residual-differences["static"])))
    # A sub-mm absolute path difference and its time-dependent component are
    # reported separately. A constant complex phase cancels in power.
    assert returned==80 and peak_delay<1e-4 and peak_rate<1e-5 and trace_error<.001 and zero<1e-4
    assert relative_error<.001 and relative_hypotheses<.001
    return dict(unknown_location_records_saved=False,historical_burst_contacts=16,anchored_templates_checked=returned,
        separate_raw_pulse_times_per_template=3,independent_time_difference_step_s=.025,
        max_two_way_path_mismatch_at_anchor_m=peak_delay,max_range_rate_mismatch_at_anchor_mps=peak_rate,
        max_three_sample_template_path_difference_m=trace_error,
        peak_to_peak_difference_along_template_m=relative_error,
        largest_peak_to_peak_hypothesis_minus_static_difference_m=relative_hypotheses,
        historical_template_recovers_zero_spatial_offset_within_m=zero)


def score_refs(domains):
    sys.path.insert(0,str(HERE.parent/"october_motion_diagnostic"))
    from physical import read_historical
    refs,sites,_,_=read_historical()
    ground={k:{g:p for g,p in obs.items() if domains[g].covers(Point(*p))} for k,obs in refs.items()}
    ground={k:a for k,a in ground.items() if a}
    apparent={}
    outside=0;analytic_diff=0.
    from pyproj import Geod,Transformer
    geod=Geod(ellps="WGS84")
    to_ll=Transformer.from_crs(3035,4326,always_xy=True).transform
    from_ll=Transformer.from_crs(4326,3035,always_xy=True).transform
    for k,rows in sites.items():
        for s in rows:
            if k not in ground or s.group not in ground[k]:continue
            # Closed-form 2x2 inversion instead of the original linalg solve.
            j00,j01=s.jac[0];j10,j11=s.jac[1]
            value=-s.u_sum @ (s.basis @ s.en)
            d=value*np.array([-j01,j00])/(j00*j11-j01*j10)
            lon,lat=to_ll(*s.xy)
            lr,br,_=geod.fwd(lon,lat,np.degrees(np.arctan2(*d)),np.linalg.norm(d))
            xy=np.array(from_ll(lr,br))
            analytic_diff=max(analytic_diff,float(np.linalg.norm(xy-s.project_delta(s.delta(s.en)))))
            apparent.setdefault(k,{})[s.group]=xy
            outside+=int(not domains[s.group].covers(Point(*xy)))
    assert len(ground)==len(apparent)==14 and sum(map(len,ground.values()))==16
    table=read(HERE/"results.json")
    count=0;maxerr=0.
    with np.load(CACHE/"blind.npz") as z:
        for name in z.files:
            row=table["methods"][name];arr=z[name][:,[0,2,3]]
            assert len(arr)==row["total"]
            for key,ref in (("original_ground",ground),("diagnostic_apparent",apparent)):
                for radius in (120,200,240):
                    n,median=pair_counts(arr,ref,radius)
                    avail=row["references"][key][str(radius)]
                    assert n==avail["matched"] and len(arr)-n==avail["extra_identity_unconfirmed"]
                    if median is None:assert avail["median_distance_m"] is None
                    else:maxerr=max(maxerr,abs(median-avail["median_distance_m"]))
                    count+=1
    assert maxerr<1e-4 and analytic_diff<1e-4
    return dict(eligible_ground=len(ground),eligible_apparent=len(apparent),burst_contacts=sum(map(len,ground.values())),
        apparent_contacts_outside_actual_common_domain=outside,one_to_one_radius_and_method_checks=count,
        max_median_separation_difference_m=maxerr,max_apparent_projection_difference_m=analytic_diff),observed_phase(sites)


def main():
    sys.path.insert(0,str(HERE.parent/"finnish_independent_sea"))
    from blind import frozen_models
    _,nets,_=frozen_models(ROOT,DATA)
    blind=read(HERE/"blind.json")
    assert not blind["used_reference"]
    polys,replay=score_fields(blind,nets["sea_background"])
    matching,phase=score_refs(polys)
    out=dict(scoring_grids_and_alarms=replay,association=matching,observed_motion_template_geometry=phase,
             independently_reprojected_whole_complex_echo=False)
    (HERE/"independent_verify.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()


