"""Separate independent side-track support from scoring on fixed Newark candidates."""

from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
WEIGHT = .25
NAMES = ("original", "center_energy", "complete_range_original_fallback",
         "adaptive_equal_range", "adaptive_equal_iso", "adaptive_range_only", "availability_only")


def side_contrast(center, db, mask):
    mask = np.asarray(mask, dtype=bool)
    found = mask[:, :2].any(1) & mask[:, 2:].any(1)
    out = np.full(len(center), np.nan)
    if found.any():
        safe = np.where(mask[found], db[found], 0.)
        a = safe[:, :2].sum(1) / mask[found, :2].sum(1)
        b = safe[:, 2:].sum(1) / mask[found, 2:].sum(1)
        out[found] = np.minimum(center[found] - a, center[found] - b)
    return found, out


def conditional_ranks(feature, support):
    from scipy.stats import rankdata
    masks = np.asarray(support, dtype=bool) @ np.array([1, 2, 4, 8])
    result = np.full(len(masks), np.nan)
    for m in np.unique(masks):
        rows = (masks == m) & np.isfinite(feature)
        count = int(rows.sum())
        if count:
            result[rows] = (rankdata(feature[rows]) - 1.) / (count-1.) if count > 1 else .5
    return result


def mix(base, extra, fallback=None):
    extra = np.asarray(extra)
    candidate = (1.-WEIGHT)*base + WEIGHT*extra
    return np.where(np.isfinite(extra), candidate, base if fallback is None else fallback)


def published_basis():
    path = PUBLIC / "newark_pulse_phase_link" / "experiment.py"
    spec = importlib.util.spec_from_file_location("prior_native_phase", path)
    phase = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(phase)
    return phase


def sample_tracks(phase, points, pvp, signals, sign, need_values):
    source = signals["range_compressed"]
    carrier = signals["centered_carrier_hz"]
    ref = pvp["SRPPos"]
    tx, rx = pvp["TxPos"], pvp["RcvPos"]
    ref_dist = np.linalg.norm(tx-ref, axis=1) + np.linalg.norm(rx-ref, axis=1)
    delay = 2. * signals["relative_range_m"] / phase.sample.C
    start, step = delay[0], delay[1]-delay[0]
    support = np.zeros(len(points), dtype=bool)
    energy = np.full(len(points), np.nan)
    for low in range(0,len(points),512):
        high = min(len(points),low+512)
        xy = points[low:high, None, :]
        at = (np.linalg.norm(xy-tx, axis=-1) + np.linalg.norm(xy-rx, axis=-1) - ref_dist) / phase.sample.C
        pos = (at-start)/step
        first = np.floor(pos).astype(np.int64)
        good = ((first >= 0) & (first < source.shape[1]-1)).all(axis=1)
        support[low:high] = good
        if need_values and good.any():
            first = first[good]
            fraction = pos[good]-first
            row = np.arange(len(tx))
            pulse = ((1.-fraction)*source[row,first] + fraction*source[row,first+1])
            pulse *= np.exp((-sign*2j*np.pi)*carrier*at[good])
            amp = phase.amplitude(pulse.reshape(-1,4,64))
            idx = low + np.flatnonzero(good)
            energy[idx] = (np.abs(amp)**2).mean(axis=1)
    if need_values:
        assert np.all((energy[support]>0) & (energy[support]<=1.+1.e-13))
    return support, energy


def sides_known(phase, ctx, xy, grid, xyz, pvp, signal, sign):
    prior = phase.prior
    x,y,wet = grid
    feet = prior.feet(ctx,xy).reshape(-1,2)
    donors, coeff, water, err = prior.rowcols(feet,x,y,wet)
    assert err[water].max(initial=0.) < 1e-5
    coords = np.full((len(feet),3),np.nan)
    coords[water] = np.einsum("ia,iaj->ij",coeff[water],xyz.reshape(-1,3)[donors[water]])
    available = np.zeros(len(water),bool)
    available[water], _ = sample_tracks(phase,coords[water],pvp,signal,sign,False)
    return available.reshape(len(xy),2,4), coords.reshape(len(xy),2,4,3), water.reshape(len(xy),2,4)


def bucket(equal):
    both = equal[:,:2].any(1) & equal[:,2:].any(1)
    return np.where(equal.all(1),2,np.where(both,1,0))


def build(phase, day):
    prior = phase.prior
    ctx, arrays = prior.grid_for_day(day)
    x,y,wet,core,power,receipt = arrays
    ring = prior.ring_sum(wet.astype("i4"))
    assert np.array_equal(core,wet & (ring >= 36))
    z = prior.score_grid(power,wet,core,ring)
    peak = core & (z>0) & (z==phase.ndimage.maximum_filter(z,3,mode="constant",cval=-np.inf))
    rr,cc = np.nonzero(peak)
    xy,score = np.column_stack((x[peak],y[peak])),z[peak]
    order = np.lexsort((cc,rr,-score))
    kept = prior.greedy(order,xy)
    np.testing.assert_array_equal(kept,prior.independent_greedy(order,xy))
    xy,score = xy[kept],score[kept]
    rr,cc = rr[kept],cc[kept]
    original = receipt["alarms"]["rd"]
    assert int(peak.sum()) == original["local_maxima"]
    assert len(xy) == original["after_fixed_120m_deduplication"]
    with np.load(prior.BASE/ctx["search"]/"plane_cache.npz",allow_pickle=False) as g:
        xyz,basis,step = g["xyz"],g["basis"],float(g["spacing"])
    pvp,signal,sign = phase.read_source(day)
    core_xy = np.column_stack((x[core],y[core]))
    center_coverage,_ = sample_tracks(phase,xyz[core],pvp,signal,sign,False)
    support,paths,water_donors = sides_known(phase,ctx,core_xy,(x,y,wet),xyz,pvp,signal,sign)
    equal = support.all(axis=1)
    core_stratum = bucket(equal)
    i_core = np.full(core.shape,-1,dtype=int)
    i_core[core] = np.arange(core.sum())
    cand = i_core[rr,cc]
    assert np.all(cand >= 0) and center_coverage[cand].all()
    cand_support,cand_paths = support[cand],paths[cand]
    supported,center_e = sample_tracks(phase,xyz[rr,cc],pvp,signal,sign,True)
    assert supported.all()
    side_e = np.full(cand_support.shape,np.nan)
    rail = cand_paths[cand_support]
    valid,side_e[cand_support] = sample_tracks(phase,rail,pvp,signal,sign,True)
    assert valid.all()
    traces, checked_mask, count, rel_error = phase.slow_traces(xyz[rr,cc],pvp,signal,sign)
    assert checked_mask.all()
    np.testing.assert_allclose(center_e,phase.measures(traces,pvp["TxTime"])["window_energy"],rtol=1.e-10,atol=1.e-13)
    db = 10.*np.log10(side_e)
    center = 10.*np.log10(center_e)
    capacity = equal[cand]
    full = capacity.all(1)
    category = core_stratum[cand]
    p0 = prior.ranks(score)
    center_sorted = mix(p0,prior.ranks(center))
    enough,t = side_contrast(center,db[:,0],capacity)
    control_ok,f = side_contrast(center,db[:,1],capacity)
    any_range,v = side_contrast(center,db[:,0],cand_support[:,0])
    assert np.array_equal(enough,control_ok) and np.array_equal(enough,category>0)
    vfull = np.full(len(score),np.nan)
    vfull[full] = prior.ranks(t[full])
    raw = {
        "original":p0, "center_energy":center_sorted,
        "complete_range_original_fallback":mix(p0,vfull),
        "adaptive_equal_range":mix(p0,conditional_ranks(t,capacity),center_sorted),
        "adaptive_equal_iso":mix(p0,conditional_ranks(f,capacity),center_sorted),
        "adaptive_range_only":mix(p0,conditional_ranks(v,cand_support[:,0]),center_sorted),
        "availability_only":mix(p0,prior.ranks(capacity.sum(1))),
    }
    assert all(np.isfinite(arr).all() for arr in raw.values())
    assert np.array_equal(raw["adaptive_equal_range"][~enough],center_sorted[~enough])
    assert np.array_equal(raw["adaptive_equal_iso"][~enough],center_sorted[~enough])
    assert tuple(raw) == NAMES
    plans = {m:np.lexsort((np.arange(len(s)), -s)) for m,s in raw.items()}
    assert np.array_equal(plans["original"],np.arange(len(score)))
    views = {m:dict(cap5=idx[:5],cap20=idx[:20],z4=idx[score[idx]>=4.]) for m,idx in plans.items()}
    assert all(set(sets["z4"])==set(views["original"]["z4"]) for sets in views.values())
    assert all(len(views["original"][key])==original[key] for key in ("cap5","cap20","z4"))
    keys = {0:"center_only",1:"partial_equal_side",2:"all_equal_sides"}
    region = {n:np.zeros(core.shape,bool) for n in keys.values()}
    for tick,key in keys.items():
        region[key][core] = core_stratum==tick
    exposure = dict(
        water_scored_centres=int(core.sum()),
        actual_256_center_coverage=int(center_coverage.sum()),
        all_potential_side_tracks=int(water_donors.size),
        with_four_water_donors_side_tracks=int(water_donors.sum()),
        water_supported_rails_lost_at_native_256_boundary=int((water_donors & ~support).sum()),
        equal_two_sided_centres=int((core_stratum>0).sum()),
        one_or_more_equal_rails_counts={str(k):int(v) for k,v in sorted(Counter(equal.sum(1)).items())},
        range_axis_two_sided_centres=int((support[:,0,:2].any(1) & support[:,0,2:].any(1)).sum()),
        fixed_candidate_count=len(xy),
        actual_256_center_count=int(supported.sum()),
        fixed_candidate_counts_by_geometry={key:int((category==tick).sum()) for tick,key in keys.items()},
        independently_checked_center_mathematics=count,
        maximum_relative_center_coherent_error=rel_error,
        range_only_candidates_with_both_sides=int(any_range.sum()),
        common_support_contrast_median_db={"slant":float(np.median(t[enough])),
                                           "iso_range":float(np.median(f[enough]))},
    )
    return (ctx,xy,score,category,region,views,exposure,(xyz,basis,step),keys)


def area_by_stratum(phase, ctx, regions, xyz, basis, step):
    import shapely
    from shapely.geometry.polygon import orient
    from shapely.ops import transform
    prior = phase.prior
    common = transform(prior.TO.transform,shapely.segmentize(ctx["common"],.001))
    water_proj = prior.Transformer.from_crs(5070,32618,always_xy=True)
    chart = transform(water_proj.transform,shapely.segmentize(ctx["water"],70))
    clipping = common.intersection(chart)
    i,j = np.indices(np.array(xyz.shape[:2])+1)
    half = xyz[0,0] + ((i[...,None]-.5)*basis[1] + (j[...,None]-.5)*basis[0])*step
    nodes = prior.association.project(half,4978,32618)
    results = {}
    for name,mask in regions.items():
        rr,cc = np.nonzero(mask)
        corners = np.stack((nodes[rr,cc],nodes[rr+1,cc],nodes[rr+1,cc+1],nodes[rr,cc+1]),axis=1)
        area = shapely.coverage_union_all(shapely.polygons(corners))
        clipped = transform(prior.FROM.transform,area.intersection(clipping))
        actual_area = sum(abs(prior.GEOD.geometry_area_perimeter(orient(v,1))[0]) for v in shapely.get_parts(clipped) if v.geom_type=="Polygon")/1.e6
        results[name] = dict(scored_cells=int(mask.sum()),chart_clipped_geodesic_km2=actual_area)
    return results


def score(phase, day, values):
    prior = phase.prior
    ctx,xy,_,category,regions,views,meta,grid,keys = values
    ctx,area = prior.attach_reference_geometry(ctx)
    refs = prior.source_refs(ctx)
    report = {rule:{tag:{limit:phase.cross_check_association(xy[idx],ref)
                          for limit,idx in outs.items()}
                    for tag,outs in views.items()} for rule,ref in refs.items()}
    if day=="23":
        old = prior.READ(PUBLIC/"newark_january_complete/results.json")
        expected, exp_area = old["short_aperture_matches"], old["exposure_clipped_km2"]
    else:
        old = prior.READ(PUBLIC/ctx["search"]/"results.json")
        expected, exp_area = old["matched_one_to_one"],old["area_and_qa"]["exact_common_chart_clipped_geodesic_km2"]
    assert abs(area-exp_area)<1e-10
    for rule,table in report.items():
        assert all(appearances == expected[rule]["rd__"+lim]
                   for lim,appearances in table["original"].items())
    main = refs["bracket60"]
    proximity = (phase.geodist(main,xy)<=120.).any(axis=0)
    meta["exact_water_area_km2"] = area
    meta["area_by_equal_support"] = area_by_stratum(phase,ctx,regions,*grid)
    meta["area_sum_roundoff_km2"] = abs(sum(x["chart_clipped_geodesic_km2"] for x in meta["area_by_equal_support"].values())-area)
    assert meta["area_sum_roundoff_km2"]<1.e-6
    meta["first20_geometry_counts"] = {m:{tag:int((category[v["cap20"]]==k).sum()) for k,tag in keys.items()}
                                       for m,v in views.items()}
    meta["candidate_proximity_by_equal_support"] = {
        name:dict(close_to_reference=int((proximity&(category==k)).sum()),
                  others=int((~proximity&(category==k)).sum()),
                  maximum_main_matching=phase.cross_check_association(xy[category==k],main))
        for k,name in keys.items()}
    meta["any_candidate_reference_ceiling"] = phase.cross_check_association(xy,main)
    meta["qualified_broadcast_references"] = {k:len(v) for k,v in refs.items()}
    meta["matched_one_to_one"] = report
    meta["original_match_cells_revalidated"] = len(refs)*len(views["original"])*len(prior.GATES)
    meta["all_association_cells_independently_recomputed"] = len(refs)*len(views)*len(views["original"])*len(prior.GATES)
    return meta


def main():
    phase = published_basis()
    pre = {}
    for day in phase.prior.DAYS:
        pre[day] = build(phase,day)
        print(day,pre[day][6],flush=True)
    print("Both rankings fixed before reading broadcasts.",flush=True)
    out = {day:score(phase,day,val) for day,val in pre.items()}
    for day,result in out.items():
        print(day, {k:v["cap20"]["120"] for k,v in result["matched_one_to_one"]["bracket60"].items()},flush=True)
    report = dict(days=out,rank_weight=WEIGHT,original_candidate_coordinates_preserved=True,
                  new_source_bytes_downloaded=0, formal_confirmation="unscored",
                  unknown_traffic_status=True, all_scores_formed_before_broadcasts=True)
    (HERE/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()


