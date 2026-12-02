"""Rank the original public 64-pulse RD peaks by an aligned slant-range probe."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import rankdata
import shapely
from shapely.geometry import shape
from shapely.geometry.polygon import orient
from shapely.ops import transform

HERE = Path(__file__).resolve().parent
PUB = HERE.parent
sys.path.insert(0, str(PUB / "newark_axis_tolerance"))
from eval_sources import BASE, DAYS, E, GEOD, FROM, TO, READ, association, intake, pvp, source_refs
from eval_sources import directions
sys.path.insert(0, str(PUB / "newark_local_mapping_control"))
from geometry import rowcols
sys.path.insert(0, str(E / "denmark_rd_blind_search"))
from search import ring_sum, score_grid
from pyproj import Transformer

DISTANCE = np.array([-48., -24., 24., 48.])
WEIGHT = .25
GATES = (20, 50, 120)
NAMES = ("original", "slant_range", "iso_range_control")


def grid_for_day(day):
    search, ref, *_ = DAYS[day]
    plane = READ(PUB / search / "plane.json")
    radar = READ(PUB / ref / "radar.json")
    old = READ(PUB / search / "blind.json")
    assert old["frozen_no_labels"] and old["coordinate_projection"] == "EPSG:32618"
    assert plane["input_pulses"] == 64
    with np.load(BASE / search / "plane_cache.npz", allow_pickle=False) as src:
        xyz, basis, step, power = src["xyz"], src["basis"], float(src["spacing"]), src["rd"]
    with np.load(BASE / search / "water_domain.npz", allow_pickle=False) as src:
        wet, core, x, y = (src[k] for k in ("water", "scoreable", "center_x", "center_y"))
    assert step == 24. and np.all(~core | wet)
    assert np.all(np.isfinite(power[wet])) and np.all(power[wet] > 0)
    delta = np.hypot(*(association.project(xyz, 4978, 32618) - np.stack((x, y), axis=-1)).transpose(2, 0, 1))
    assert delta.max() < 1e-6 and int(core.sum()) == old["n_water_centres_with_36_background"]
    rr, cc = np.nonzero(core)
    i, j = np.indices(np.array(core.shape) + 1)
    half = xyz[0, 0] + ((i[..., None] - .5) * basis[1] + (j[..., None] - .5) * basis[0]) * step
    nodes = association.project(half, 4978, 32618)
    corners = np.stack((nodes[rr, cc], nodes[rr+1, cc], nodes[rr+1, cc+1], nodes[rr, cc+1]), axis=1)
    domain = shapely.coverage_union_all(shapely.polygons(corners))
    assert domain.is_valid and np.all(shapely.intersects_xy(domain, x[core], y[core]))
    return dict(day=day, search=search, ref=ref, plane=plane, radar=radar, domain=domain), (x,y,wet,core,power,old)


def feet(ctx, coord):
    ll = np.column_stack(FROM.transform(*coord.T))
    samples, _ = pvp(ctx)
    east, north = directions(ll, samples).T
    bearing = np.degrees(np.arctan2(east, north))
    all_feet = []
    for side in (0., 90.):
        phi = bearing[:, None] + side + 180. * (DISTANCE < 0)
        x, y, _ = GEOD.fwd(np.broadcast_to(ll[:, [0]], phi.shape),
                            np.broadcast_to(ll[:, [1]], phi.shape), phi,
                            np.broadcast_to(np.abs(DISTANCE), phi.shape))
        all_feet.append(np.stack(TO.transform(x, y), axis=-1))
    return np.stack(all_feet, axis=1)


def ranks(u):
    assert len(u) > 1 and np.isfinite(u).all()
    return (rankdata(u, method="average") - 1.) / (len(u) - 1.)


def greedy(order, xy):
    tree = cKDTree(xy)
    chosen = []
    omitted = np.zeros(len(xy), dtype=bool)
    for i in order:
        if omitted[i]:
            continue
        chosen.append(i)
        omitted[tree.query_ball_point(xy[i], 120.)] = True
    return np.asarray(chosen, dtype=int)


def independent_greedy(order, coord):
    """Verify greedy suppression by direct pairwise distance against previous choices."""
    kept = []
    for i in order:
        delta = coord[kept] - coord[i]
        if not np.any(np.sum(delta * delta, axis=1) <= 120.**2):
            kept.append(i)
    return np.asarray(kept, dtype=int)


def orders(ctx, arrays):
    x,y,wet,core,power,receipt = arrays
    ring = ring_sum(wet.astype("i4"))
    assert np.array_equal(core, wet & (ring >= 36))
    z = score_grid(power, wet, core, ring)
    peak = core & (z > 0) & (z == ndimage.maximum_filter(z,3,mode="constant",cval=-np.inf))
    rr,cc = np.nonzero(peak)
    xy = np.column_stack((x[peak],y[peak]))
    value = z[peak]
    base = np.lexsort((cc,rr,-value))
    targets = feet(ctx, xy)
    inds, coef, valid, err = rowcols(targets.reshape(-1,2), x, y, wet)
    support = valid.reshape(len(xy),2,4).all((1,2))
    assert support.sum() > 20
    rowids = inds.reshape(len(xy),2,4,4)[support]
    weights = coef.reshape(len(xy),2,4,4)[support]
    assert np.isclose(weights.sum(axis=-1),1.,atol=1e-12).all()
    sample = np.sum(power.ravel()[rowids]*weights,axis=-1)
    assert np.all(sample>0)
    db = 10.*np.log10(sample)
    c0 = 10.*np.log10(power[peak][support, None])
    # A high value needs the center to be bright relative to both sides of the axis.
    contrast = np.minimum(c0-db[:,:,:2].mean(axis=-1), c0-db[:,:,2:].mean(axis=-1))
    plan = {"original": base}
    percentile = ranks(value)
    for axis, name in enumerate(NAMES[1:]):
        change = percentile.copy()
        change[support] = (1-WEIGHT)*percentile[support] + WEIGHT*ranks(contrast[:,axis])
        plan[name] = np.lexsort((cc,rr,-change))

    outputs = {}
    check = receipt["alarms"]["rd"]
    assert len(rr) == check["local_maxima"]
    for name, order in plan.items():
        keep = greedy(order,xy)
        assert np.array_equal(keep,independent_greedy(order,xy))
        if name == "original":
            assert len(keep) == check["after_fixed_120m_deduplication"]
        # Keep the original scale and membership floor for the fixed score threshold.
        outputs[name] = {"cap5": xy[keep[:5]], "cap20": xy[keep[:20]], "z4": xy[keep[value[keep]>=4.]]}
    assert all(len(outputs["original"][k])==check[k] for k in outputs["original"])
    summary = dict(raw_positive_peaks=len(rr), two_axis_complete_peaks=int(support.sum()),
                   unsupported_peaks=int((~support).sum()),
                   samples_per_axis=len(DISTANCE),
                   physical_interpolation_closure_max_m=float(err.reshape(len(xy),2,4)[support].max()),
                   contrast_medians_db=dict(zip(NAMES[1:],np.median(contrast,axis=0).tolist(),strict=True)),
                   cap20_new_locations={name:len(set(map(tuple,out["cap20"])) -
                                              set(map(tuple,outputs["original"]["cap20"]))) for name,out in outputs.items()},
                   counts={name:{k:len(arr) for k,arr in out.items()} for name,out in outputs.items()})
    return outputs, summary


def attach_reference_geometry(ctx):
    common = shape(READ(BASE / ctx["ref"] / "private/newark/common_geometry.geojson"))
    project, water = intake.water(common)
    common_utm = transform(TO.transform, shapely.segmentize(common,.001))
    chart_utm = transform(Transformer.from_crs(5070,32618,always_xy=True).transform,
                          shapely.segmentize(water,70))
    clipped = transform(FROM.transform, ctx["domain"].intersection(chart_utm).intersection(common_utm))
    area = sum(abs(GEOD.geometry_area_perimeter(orient(p,1))[0])
               for p in shapely.get_parts(clipped) if p.geom_type=="Polygon") / 1e6
    return dict(ctx,common=common,project=project,water=water),area


def match(rows, xy):
    cand = np.column_stack(FROM.transform(*xy.T))
    shape = (len(rows),len(cand))
    if all(shape):
        reflon,reflat = (np.broadcast_to(a[:,None],shape) for a in rows.T)
        candlon,candlat = (np.broadcast_to(a[None,:],shape) for a in cand.T)
        dist = GEOD.inv(reflon,reflat,candlon,candlat)[2]
    else:
        dist = np.empty(shape)
    return {str(g): association.counts(dist,g)["matched"] for g in GATES}


def compare(day, ctx, out, summary):
    ctx,area = attach_reference_geometry(ctx)
    refs = source_refs(ctx)
    summary.update(exact_common_chart_clipped_geodesic_km2=area, reference={k:len(v) for k,v in refs.items()})
    actual = {rule: {name: {key:match(rows,xy) for key,xy in arm.items()}
                     for name,arm in out.items()} for rule,rows in refs.items()}
    if day == "23":
        prior = READ(PUB / "newark_january_complete" / "results.json")
        expected, exp_area = prior["short_aperture_matches"], prior["exposure_clipped_km2"]
    else:
        prior = READ(PUB / ctx["search"] / "results.json")
        expected = prior["matched_one_to_one"]
        exp_area = prior["area_and_qa"]["exact_common_chart_clipped_geodesic_km2"]
    assert np.isclose(area,exp_area,rtol=0,atol=1e-10)
    checked = 0
    for rule,routes in actual.items():
        for key,score in routes["original"].items():
            assert score == expected[rule]["rd__"+key]
            checked += len(score)
    summary.update(matched_one_to_one=actual, previous_alarm_counts_reproduced=True,
                   previous_match_entries_reproduced=checked,
                   direct_euclidean_suppression_independent=True)
    return summary


def main():
    blinded = {}
    for day in DAYS:
        ctx, arrays = grid_for_day(day)
        out, summary = orders(ctx, arrays)
        blinded[day] = ctx, out, summary
        print(day, summary["raw_positive_peaks"], summary["two_axis_complete_peaks"], flush=True)
    # All rankings are fixed before the broadcast reference datastream is opened.
    report = {d: compare(d,*b) for d,b in blinded.items()}
    for day,rec in report.items():
        print(day,"each side 60s",rec["reference"]["bracket60"], flush=True)
        print({k:v["cap20"]["120"] for k,v in rec["matched_one_to_one"]["bracket60"].items()}, flush=True)
    out = dict(days=report, weight=WEIGHT, physical_sample_distances_m=DISTANCE.tolist(),
               main_arm="cap20", matching_rule="bracket60 and 120 m",
               public_ordinary_completed_input_only=True, no_identity_used_in_ranking=True,
               full_traffic_recall=None, precision=None, true_false_alarm_density=None,
               formal_confirmation="unscored")
    (HERE / "results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()

