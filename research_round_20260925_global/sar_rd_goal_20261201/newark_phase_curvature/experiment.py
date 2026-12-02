"""Evaluate ordered residual-phase curvature on ordinary fixed Newark candidates."""

import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
WINDOW, LAG = 64, 4
SEED = 20261202
DONOR_PERCENTILE_GATE = .05
DONOR_REFERENCE_GATE_M = 250


def unit_phasors(samples):
    magnitude = np.abs(samples)
    return np.divide(samples, magnitude, where=magnitude > 0, out=np.zeros_like(samples))


def concentration(phase):
    first = phase[..., LAG:] * phase[..., :-LAG].conj()
    second = first[..., LAG:] * first[..., :-LAG].conj()
    return np.abs(second.mean(axis=-1)).mean(axis=1)


def phase_curvature(traces):
    phase = unit_phasors(np.asarray(traces).reshape(-1, 4, WINDOW))
    rng = np.random.default_rng(SEED)
    permutation = np.stack([rng.permutation(WINDOW) for _ in range(4)])
    control = np.take_along_axis(phase, permutation[None], axis=2)
    np.testing.assert_array_equal(np.sort(np.abs(control), axis=2), np.sort(np.abs(phase), axis=2))
    return concentration(phase), concentration(control)


def gated_pairing(cost, allowed):
    """Find maximum-cardinality valid pairs, then minimize total real-pair cost."""
    if not len(cost) or not allowed.any():
        return np.empty((0, 2), dtype=int)
    penalty = (float(np.max(cost[allowed])) + 1.) * (len(cost) + 1)
    augmented = np.column_stack((np.where(allowed, cost, 2.*penalty),
                                 np.full((len(cost), len(cost)), penalty)))
    rows, cols = linear_sum_assignment(augmented)
    good = cols < cost.shape[1]
    assert np.all(allowed[rows[good], cols[good]])
    return np.column_stack((rows[good], cols[good]))


def fixed_candidates(phase, day):
    prior = phase.prior
    ctx, arrays = prior.grid_for_day(day)
    x, y, wet, core, power, receipt = arrays
    ring = prior.ring_sum(wet.astype("i4"))
    np.testing.assert_array_equal(core, wet & (ring >= 36))
    base = prior.score_grid(power, wet, core, ring)
    peak = core & (base > 0) & (base == phase.ndimage.maximum_filter(
        base, 3, mode="constant", cval=-np.inf))
    rr, cc = np.nonzero(peak)
    coord, score = np.column_stack((x[peak], y[peak])), base[peak]
    order = np.lexsort((cc, rr, -score))
    keep = prior.greedy(order, coord)
    np.testing.assert_array_equal(keep, prior.independent_greedy(order, coord))
    original = receipt["alarms"]["rd"]
    assert len(coord) == original["local_maxima"]
    assert len(keep) == original["after_fixed_120m_deduplication"]
    with np.load(prior.BASE / ctx["search"] / "plane_cache.npz", allow_pickle=False) as archive:
        xyz = archive["xyz"][peak][keep]
    return ctx, coord[keep], score[keep], xyz, original


def order_before_references(phase, day):
    ctx, xy, score, xyz, original = fixed_candidates(phase, day)
    pvp, source, sign = phase.read_source(day)
    traces, support, checked, error = phase.slow_traces(xyz, pvp, source, sign)
    assert len(traces) == len(xy) and support.all()
    true, shuffled = phase_curvature(traces)
    held_clock = pvp["TxTime"]
    energy = phase.measures(traces, held_clock)["window_energy"]
    first_win = unit_phasors(traces[:8, :WINDOW])
    loop_values = np.array([abs(np.mean([z[t+2*LAG]*z[t]*z[t+LAG].conj()**2
                              for t in range(WINDOW-2*LAG)])) for z in first_win])
    expected_first = concentration(first_win[:, None])
    np.testing.assert_allclose(loop_values, expected_first, rtol=0, atol=2.e-14)
    direct_error = float(np.max(np.abs(loop_values - expected_first)))
    raw = dict(window_energy=energy, curvature=true, phase_shuffled=shuffled)
    base_rank = phase.prior.ranks(score)
    rank = {name:phase.prior.ranks(values) for name,values in raw.items()}
    ranked = {
        "original": base_rank,
        "window_energy": .75*base_rank + .25*rank["window_energy"],
        "curvature": .75*base_rank + .25*rank["curvature"],
        "phase_shuffled": .75*base_rank + .25*rank["phase_shuffled"],
        "energy_plus_curvature": .75*base_rank + .125*(rank["window_energy"]+rank["curvature"]),
        "energy_plus_shuffled": .75*base_rank + .125*(rank["window_energy"]+rank["phase_shuffled"]),
    }
    plans = {}
    for arm, updated in ranked.items():
        indices = np.lexsort((np.arange(len(updated)), -updated))
        assert len(np.unique(indices)) == len(score)
        plans[arm] = dict(cap5=indices[:5], cap20=indices[:20], z4=indices[score[indices]>=4.])
    assert all(len(plans["original"][k]) == original[k] for k in plans["original"])
    assert all(set(arm["z4"]) == set(plans["original"]["z4"]) for arm in plans.values())
    step = np.diff(held_clock)
    qa = dict(fixed_candidates=len(xy), complete_real256=int(support.sum()),
              checked_geometric_power=checked,
              maximum_relative_error_geometric_power=error,
              maximum_error_independent_phase_difference=direct_error,
              pulse_interval_us=[float(v*1e6) for v in (np.min(step),np.median(step),np.max(step))],
              feature_quantiles={k:np.quantile(u,[.05,.5,.95]).tolist() for k,u in raw.items()})
    return ctx, xy, score, raw, ranked, plans, qa


def matched_controls(phase, xy, score, refs, qa, features):
    main, broader = refs["bracket60"], refs["bracket120"]
    geo = phase.geodist(main, xy)
    pairs = gated_pairing(geo, geo <= 120.)
    assert len(pairs) == phase.cross_check_association(xy, main)["120"]
    known = pairs[:, 1]
    distant = np.flatnonzero(np.all(phase.geodist(broader, xy) > DONOR_REFERENCE_GATE_M, axis=0))
    percentile = phase.prior.ranks(score)
    distance = np.abs(percentile[known,None] - percentile[distant])
    paired = gated_pairing(distance, distance <= DONOR_PERCENTILE_GATE)
    target, control = known[paired[:,0]], distant[paired[:,1]]
    gap = percentile[target] - percentile[control]
    assert len(np.unique(control)) == len(control)
    compared = {}
    for key, values in features.items():
        offset = values[target] - values[control]
        compared[key] = dict(wins=int(np.count_nonzero(offset > 1e-12)),
                             ties=int(np.count_nonzero(np.abs(offset) <= 1e-12)),
                             losses=int(np.count_nonzero(offset < -1e-12)),
                             median_feature_difference=float(np.median(offset)) if len(offset) else None)
    qa.update(known_reference_candidates=int(len(known)), reference_remote_candidates=len(distant),
              fixed_same_score_matched_pairs=len(paired),
              percentile_absolute_difference_median=float(np.median(abs(gap))) if len(gap) else None,
              percentile_absolute_difference_max=float(np.max(abs(gap))) if len(gap) else None,
              compared_features=compared)


def score(phase, day, plan):
    prior = phase.prior
    ctx, xy, base, raw, ranked, plans, result = plan
    ctx, exposure = prior.attach_reference_geometry(ctx)
    refs = prior.source_refs(ctx)
    table = {}
    for rule, rows in refs.items():
        table[rule] = {
            name:{tag:phase.cross_check_association(xy[index], rows) for tag,index in arms.items()}
            for name,arms in plans.items()}
    prev = phase.prior.READ(HERE.parent/"newark_pulse_phase_link"/"results.json")["days"][day]
    assert np.isclose(exposure, prev["exact_common_chart_clipped_geodesic_km2"], rtol=0, atol=1e-10)
    for rule in refs:
        for name in ("original", "window_energy"):
            assert table[rule][name] == prev["matched_one_to_one"][rule][name]
    diagnostics = dict(baseline_percentile=ranked["original"], **raw)
    matched_controls(phase, xy, base, refs, result, diagnostics)
    result.update(exact_exposure_km2=exposure, reference={k:len(v) for k,v in refs.items()},
                  all_fixed_candidate_ceiling=prev["all_fixed_candidate_match_ceiling"],
                  matches=table, cross_checked_match_cells=len(refs)*len(plans)*3*len(prior.GATES),
                  reproduced_prior_match_cells=len(refs)*2*3*len(prior.GATES))
    return result


def run():
    reader = HERE.parent / "newark_pulse_phase_link" / "experiment.py"
    spec = importlib.util.spec_from_file_location("newark_pulse_parent", reader)
    phase = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(phase)
    fixed = {day:order_before_references(phase, day) for day in phase.prior.DAYS}
    print("Fixed candidate lists and all rankings built before references.", flush=True)
    by_day = {day:score(phase, day, experiment) for day,experiment in fixed.items()}
    for day, output in by_day.items():
        print(day, {k:v["cap20"]["120"] for k,v in output["matches"]["bracket60"].items()},
              "matched-controls",output["fixed_same_score_matched_pairs"],output["compared_features"],
              flush=True)
    report = dict(days=by_day, sequence_lag_pulses=LAG, window_pulses=WINDOW, permutation_seed=SEED,
                  donor_percentile_gate=DONOR_PERCENTILE_GATE,
                  donor_reference_distance_m=DONOR_REFERENCE_GATE_M, sequence_weight=.25,
                  matched_to_qualified_broadcast_reference_only=True, fixed_candidate_positions=True,
                  true_false_alarm_density=None, downloaded_new_bytes=0, formal_confirmation="unscored")
    (HERE/"results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    run()

