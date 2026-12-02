"""Compare shape-controlled background windows on fixed Newark RD candidates."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ROOT = Path("E:/SAR/seal/research_notes/sar_rd_goal_20261201")
sys.path.insert(0, str(ROOT / "denmark_sar_teacher/private/geodeps"))
sys.path.insert(0, str(PUBLIC / "newark_cross_day_tail"))
from experiment import load_module, counts, prefix_scan, choose_lock

DAYS = ("23", "28")
BASIS = ("isotropic", "long_slant_range", "long_iso_range")
GUARD_M, OUTER_M, MIN_CELLS = 72., 144., 36
CONTROL_SEED = 2160
GATE = 120.


def shape_distances(offset, axis):
    """Return Euclidean and both equal-area ellipsoid-normalized distances."""
    radial = offset @ axis
    tangent = offset @ np.array([-axis[1], axis[0]])
    return np.array([radial**2 + tangent**2, radial**2/2 + tangent**2*2,
                     radial**2*2 + tangent**2/2])


def zscore(center, local):
    std = local.std()
    if std <= 0:
        raise ValueError("Background window has zero dB variance")
    return (center-local.mean())/std


def observed(prior, day):
    ctx, (x, y, water, core, power, receipt) = prior.grid_for_day(day)
    zmap = prior.score_grid(power, water, core, prior.ring_sum(water.astype("i4")))
    peak = core & (zmap > 0) & (zmap == ndimage.maximum_filter(zmap, 3, mode="constant", cval=-np.inf))
    rows, cols = np.nonzero(peak)
    points = np.column_stack((x[peak], y[peak]))
    score = zmap[peak]
    order = np.lexsort((cols, rows, -score))
    keep = prior.greedy(order, points)
    np.testing.assert_array_equal(keep, prior.independent_greedy(order, points))
    assert len(keep) == receipt["alarms"]["rd"]["after_fixed_120m_deduplication"]
    points, score, center_db = points[keep], score[keep], 10*np.log10(power[peak][keep])
    ll = np.column_stack(prior.FROM.transform(*points.T))
    pvs, _ = prior.pvp(ctx)
    east, north = prior.directions(ll,pvs).T
    bearing = np.degrees(np.arctan2(east,north))
    lon, lat, _ = prior.GEOD.fwd(*ll.T, bearing, np.ones(len(ll)))
    axis = np.column_stack(prior.TO.transform(lon,lat))-points
    axis /= np.linalg.norm(axis,axis=1)[:,None]
    bg_xy, bg_db = np.column_stack((x[water],y[water])), 10*np.log10(power[water])
    lottery = np.random.default_rng(CONTROL_SEED).permutation(len(bg_xy))
    tree = cKDTree(bg_xy)
    values = {a: score.copy() for a in ("original", *BASIS, *(a+"_all" for a in BASIS))}
    sample_sizes = np.zeros((len(points),len(BASIS)),dtype=int)
    independently_checked = 0
    for index, (point, vector, center) in enumerate(zip(points,axis,center_db,strict=True)):
        ids = np.array(tree.query_ball_point(point,OUTER_M*np.sqrt(2)),dtype=int)
        offsets = bg_xy[ids]-point
        variant = shape_distances(offsets,vector)
        guard = variant[0] > GUARD_M**2
        memberships = [ids[guard & (squared <= OUTER_M**2)] for squared in variant]
        sample_sizes[index] = list(map(len,memberships))
        if index % 23 == 0:
            # An independent rotated-coordinate construction over the full water mask.
            theta = np.arctan2(vector[1],vector[0])
            cosine, sine = np.cos(theta),np.sin(theta)
            pos = (bg_xy-point) @ np.array([[cosine,-sine],[sine,cosine]])
            inside = pos[:,0]**2+pos[:,1]**2 > GUARD_M**2
            scales = ((1.,1.),(np.sqrt(2),1./np.sqrt(2)),(1./np.sqrt(2),np.sqrt(2)))
            for arm, scale in zip(memberships,scales,strict=True):
                v = np.linalg.norm(pos/scale,axis=1)
                np.testing.assert_array_equal(np.sort(arm),np.flatnonzero(inside & (v <= OUTER_M)))
                independently_checked += 1
        common_size = sample_sizes[index].min()
        if common_size < MIN_CELLS:
            continue
        for arm, ids in zip(BASIS,memberships,strict=True):
            lottery_order = np.argsort(lottery[ids],kind="stable")
            equal_count = bg_db[ids[lottery_order[:common_size]]]
            values[arm][index] = zscore(center,equal_count)
            values[arm+"_all"][index] = zscore(center,bg_db[ids])
    support = sample_sizes.min(axis=1) >= MIN_CELLS
    for score_list in values.values():
        assert np.isfinite(score_list).all()
        np.testing.assert_array_equal(score_list[~support],score[~support])
    info = dict(candidates=len(points),supported_all_shapes=int(support.sum()),
                fallback_all_shapes=int((~support).sum()),
                exact_geometry_full_mask_checks=independently_checked,
                supported_cell_count_min_median_max=np.percentile(
                    sample_sizes.min(axis=1)[support],[0,50,100]).tolist(),
                available_cell_count_min_median_max={
                    a:np.percentile(sample_sizes[:,i],[0,50,100]).tolist()
                    for i,a in enumerate(BASIS)})
    return ctx, points, values, info


def attach(prior, scene, baseline):
    ctx, xy, values, info = scene
    ctx, area = prior.attach_reference_geometry(ctx)
    assert np.isclose(area,baseline["area_km2"],rtol=0.,atol=1e-10)
    refs = prior.source_refs(ctx)["bracket60"]
    assert len(refs) == baseline["reference_count"]
    lonlat = np.column_stack(prior.FROM.transform(*xy.T))
    dim = (len(refs),len(xy))
    a,b = (np.broadcast_to(r[:,None],dim) for r in refs.T)
    u,v = (np.broadcast_to(p[None,:],dim) for p in lonlat.T)
    eligible = prior.GEOD.inv(a,b,u,v)[2] <= GATE
    budget = int(area//1000)
    target = (4*len(refs)+4)//5

    def audit(name, point):
        alarms = xy[values[name]>=point["threshold"]]
        assert int(len(alarms)) == point["alarms"]
        assert prior.match(refs,alarms)[str(int(GATE))] == point["matched"]

    outcomes = {}
    for name, score in values.items():
        search = prefix_scan(score,eligible)
        lock = choose_lock(search,budget)
        one = choose_lock(search,1,require_precision=False)
        high = min((p for p in search if p["matched"]>=target),
                   key=lambda p:(p["extra"],-p["threshold"]), default=None)
        for point in (lock,one,high,search[-1]):
            if point is not None:
                audit(name,point)
        order = np.argsort(-score,kind="stable")
        top20 = prior.match(refs,xy[order[:20]])[str(int(GATE))]
        selected = np.zeros(len(xy))
        selected[order[:20]] = 1.
        assert top20 == counts(selected,eligible,1.)["matched"]
        outcomes[name] = dict(locked_if_this_day=lock,top20=top20,
                              top20_breaks_tie=bool(score[order[19]]==score[order[20]]),
                              threshold_4=counts(score,eligible,4.),
                              posthoc_at_most_one_extra=one,
                              posthoc_minimum_extra_at_recall80=high,
                              all_candidates=search[-1],unique_thresholds=len(search))
    assert outcomes["original"]["top20"] == baseline["arms"]["original_z"]["top20_matched"]
    assert outcomes["original"]["all_candidates"]["matched"] == baseline["arms"]["original_z"]["all_candidates"]["matched"]
    info.update(area_km2=area,budget=budget,reference_count=len(refs),target_hits=target, outcomes=outcomes)
    return info, audit, eligible


def replay(calibration, testing, selected, audit):
    arms = {}
    for name, score in selected.items():
        lock = calibration["outcomes"][name]["locked_if_this_day"]
        held = counts(score,testing,lock["threshold"])
        audit(name,held)
        arms[name] = held
    return arms


def run():
    prior = load_module("newark_geometry_inputs",PUBLIC/"newark_local_range_rerank"/"experiment.py")
    plans = {day:observed(prior,day) for day in DAYS}
    historical = prior.READ(PUBLIC/"newark_local_empirical_tail"/"results.json")["days"]
    previous, audit_previous, ref_previous = attach(prior,plans["23"],historical["23"])
    # All ranks were fixed before either reference was loaded; Jan 23 calibration is
    # complete before attaching Jan 28's independent broadcast reference.
    later, audit_later, ref_later = attach(prior,plans["28"],historical["28"])
    forward = replay(previous,ref_later,plans["28"][2],audit_later)
    reverse = replay(later,ref_previous,plans["23"][2],audit_previous)
    report = dict(days={"23":previous,"28":later},
                  primary_23_lock_28_replay=forward,
                  reverse_28_lock_23_diagnostic=reverse,
                  match_gate_m=GATE, source_pulses=64,
                  actual_target_shapes_fixed_before_references=True,
                  unmatched_may_include_unreported_vessel=True,
                  guard_m=GUARD_M, outer_equivalent_radius_m=OUTER_M,
                  min_cells_per_shape=MIN_CELLS, fixed_background_thinning_seed=CONTROL_SEED,
                  formal_confirmation="unscored")
    (HERE/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for day in DAYS:
        print(day, report["days"][day]["supported_all_shapes"],
              {k:(v["top20"],v["threshold_4"]["matched"],v["threshold_4"]["extra"])
               for k,v in report["days"][day]["outcomes"].items()})
    print("forward", {k:(v["matched"],v["extra"]) for k,v in forward.items()})
    print("reverse", {k:(v["matched"],v["extra"]) for k,v in reverse.items()})


if __name__ == "__main__":
    run()

