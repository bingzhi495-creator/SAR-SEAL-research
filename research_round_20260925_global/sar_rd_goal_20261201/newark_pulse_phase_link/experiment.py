"""Rerank fixed Newark 64-pulse RD peaks using genuine interwindow phase."""

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
RESEARCH = Path("E:/SAR/seal/research_notes/sar_rd_goal_20261201")
sys.path.insert(0, str(RESEARCH / "denmark_sar_teacher/private/geodeps"))

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, PUBLIC / path)
    bound = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bound)
    return bound


prior = module_at("range_baseline", "newark_local_range_rerank/experiment.py")
sys.path.insert(0, str(PUBLIC / "phase_history_rd"))
import sample
import plane

WIN = np.hanning(64)
WEIGHT = .25
NAMES = ("original", "repeat64", "phase_link", "window_energy", "shift_frequency")


def amplitude(x):
    denominator = np.sqrt(np.sum(WIN**2) * np.sum(np.abs(x)**2, axis=-1))
    assert np.all(denominator > 0)
    return np.sum(x * WIN, axis=-1) / denominator


def measures(x, clock):
    real = amplitude(x.reshape(len(x), 4, 64))
    repeat = np.tile(x[:, 96:160], (1, 4)).reshape(len(x), 4, 64)
    artificial = amplitude(repeat)
    shifted_hz = .25*255 / (clock[-1]-clock[0])
    wrong = x * np.exp(-2j*np.pi*shifted_hz*(clock-clock[0]))
    wrong = amplitude(wrong.reshape(len(x), 4, 64))
    stats = {
        "repeat64": np.abs(artificial.mean(axis=1))**2,
        "phase_link": np.abs(real.mean(axis=1))**2,
        "window_energy": (np.abs(real)**2).mean(axis=1),
        "shift_frequency": np.abs(wrong.mean(axis=1))**2,
    }
    np.testing.assert_array_equal(stats["repeat64"], np.abs(amplitude(x[:, 96:160]))**2)
    assert np.all(stats["phase_link"] <= stats["window_energy"] + 1e-14)
    assert all(np.all((0 <= a) & (a <= 1. + 1e-14)) for a in stats.values())
    return stats


def read_source(day):
    if day == "23":
        sys.path.insert(0, str(PUBLIC / "newark_longer_cpi23"))
        import acquire
        reader, meta, center, pvp = acquire.layout()
        binary = reader.part(center - 96*acquire.ROW, 256*acquire.ROW)
        iq = np.frombuffer(binary, dtype=sample.FORMATS[meta[4]]).reshape(256, -1, 2)
        pulses = (iq[:, :, 0].astype(float)+1j*iq[:, :, 1].astype(float))*pvp.get("AmpSF",np.ones(256))[:,None]
    else:
        day28 = module_at("jan28_source", "newark_longer_cpi28/source.py")
        pulses, pvp, meta = day28.signals()
    assert len(pulses) == 256
    return pvp, sample.calculate(meta[3], pulses, pvp), meta[3]


def slow_traces(xyz, pvp, sig, sign):
    clock = pvp["TxTime"]
    ref = pvp["SRPPos"]
    tx, rx = pvp["TxPos"], pvp["RcvPos"]
    source = sig["range_compressed"]
    bins = 2. * sig["relative_range_m"] / sample.C
    d0, step = bins[0], bins[1]-bins[0]
    ref_len = np.linalg.norm(tx-ref, axis=1)+np.linalg.norm(rx-ref, axis=1)
    carrier = sig["centered_carrier_hz"]
    dt = (np.linalg.norm(tx-xyz[:,None],axis=-1)+np.linalg.norm(rx-xyz[:,None],axis=-1)-ref_len)/sample.C
    ci = (dt-d0) / step
    base = np.floor(ci).astype(int)
    supported = np.all((base >= 0) & (base < source.shape[1]-1), axis=1)
    low = base[supported]
    frac = ci[supported] - low
    at = np.arange(len(clock))
    unaligned = (1-frac)*source[at, low] + frac*source[at,low+1]
    traces = unaligned * np.exp(-sign*2j*np.pi*carrier*dt[supported])
    assert np.isfinite(traces).all()
    checked = np.flatnonzero(supported)[:24]
    compare = plane.transfer(xyz[checked],pvp,sig,sign)
    assert np.all(compare["valid"])
    power = np.abs(traces[:len(checked)]@np.hanning(len(clock)))**2
    err = float(np.max(np.abs(compare["short_aperture"]-power))/np.max(power))
    assert err < 2e-7
    return traces, supported, len(checked), err


def candidate_orders(day):
    ctx, arrays = prior.grid_for_day(day)
    x,y,wet,core,power,receipt = arrays
    ring = prior.ring_sum(wet.astype("i4"))
    assert np.array_equal(core, wet & (ring >= 36))
    z = prior.score_grid(power, wet, core, ring)
    peak = core & (z > 0) & (z == ndimage.maximum_filter(z,3,mode="constant",cval=-np.inf))
    rr, cc = np.nonzero(peak)
    xy, zz = np.column_stack((x[peak],y[peak])), z[peak]
    order = np.lexsort((cc,rr,-zz))
    keep = prior.greedy(order, xy)
    np.testing.assert_array_equal(keep, prior.independent_greedy(order,xy))
    original = receipt["alarms"]["rd"]
    assert int(peak.sum()) == original["local_maxima"] and len(keep) == original["after_fixed_120m_deduplication"]
    xy, score = xy[keep], zz[keep]
    with np.load(prior.BASE / ctx["search"] / "plane_cache.npz", allow_pickle=False) as old:
        xyz = old["xyz"][peak][keep]
    pvp, transformed, sign = read_source(day)
    traces, support, checked, error = slow_traces(xyz, pvp, transformed,sign)
    measures_by_arm = measures(traces, pvp["TxTime"])
    ords = {"original": np.arange(len(xy))}
    baseline = prior.ranks(score)
    for arm, value in measures_by_arm.items():
        update = baseline.copy()
        update[support] = (1.-WEIGHT)*baseline[support]+WEIGHT*prior.ranks(value)
        after = np.lexsort((np.arange(len(xy)), -update))
        assert np.array_equal(np.sort(after), np.arange(len(xy)))
        ords[arm] = after

    limits = {}
    for arm, indices in ords.items():
        limits[arm] = {"cap5": xy[indices[:5]], "cap20": xy[indices[:20]], "z4": xy[indices[score[indices]>=4.]]}
    assert all(len(limits["original"][k]) == original[k] for k in limits["original"])
    assert all(set(map(tuple,d["z4"])) == set(map(tuple,limits["original"]["z4"])) for d in limits.values())
    report = dict(positive_central_peaks=len(rr), fixed_candidates_after_120m=len(keep),
        with_complete_256=int(support.sum()), fallback_without_full_256=int((~support).sum()),
        comparison_with_existing_physical_coherent_power_points=checked, maximum_relative_peak_power_error=error,
        input_pulses=len(pvp["TxTime"]), actual_end_to_end_ms=float(np.ptp(pvp["TxTime"])*1000),
        measured_physics={arm:np.quantile(v,[.05,.5,.95]).tolist() for arm,v in measures_by_arm.items()},
        changed_top20_candidates={arm:len(set(map(tuple, d["cap20"])) -
                                   set(map(tuple,limits["original"]["cap20"]))) for arm,d in limits.items()})
    return ctx, xy, score, support, measures_by_arm, limits, report


def geodist(rows, xy):
    if len(rows) == 0 or len(xy) == 0:
        return np.empty((len(rows), len(xy)))
    cand = np.column_stack(prior.FROM.transform(*xy.T))
    shape = (len(rows),len(cand))
    a, b = (np.broadcast_to(q[:,None],shape) for q in rows.T)
    u, v = (np.broadcast_to(q[None,:],shape) for q in cand.T)
    return prior.GEOD.inv(a,b,u,v)[2]


def cross_check_association(xy, refs):
    direct = geodist(refs, xy)
    qa = {}
    for threshold in prior.GATES:
        if direct.size:
            matched = maximum_bipartite_matching(csr_matrix(direct<=threshold), perm_type="column")
            qa[str(threshold)] = int((matched >= 0).sum())
        else:
            qa[str(threshold)] = 0
    assert qa == prior.match(refs, xy)
    return qa


def evaluate(day, plan):
    ctx, xy, score, support, by_arm, limits, summary = plan
    ctx, area = prior.attach_reference_geometry(ctx)
    refs = prior.source_refs(ctx)
    table = {rule:{arm:{setting:cross_check_association(coords, rows)
                       for setting,coords in calls.items()}
                   for arm,calls in limits.items()}
             for rule,rows in refs.items()}
    if day == "23":
        receipt = prior.READ(PUBLIC/"newark_january_complete/results.json")
        baseline, old_area = receipt["short_aperture_matches"], receipt["exposure_clipped_km2"]
    else:
        receipt = prior.READ(PUBLIC/"newark_jan28_search/results.json")
        baseline, old_area = receipt["matched_one_to_one"], receipt["area_and_qa"]["exact_common_chart_clipped_geodesic_km2"]
    assert np.isclose(area,old_area,rtol=0,atol=1e-10)
    assert all(d["original"][k] == baseline[rule]["rd__"+k] for rule,d in table.items() for k in d["original"])
    main = refs["bracket60"]
    distance = geodist(main, xy[support])
    close = (distance <= 120).any(axis=0)
    cuts = np.quantile(score[support],[.25,.5,.75])
    quartile = np.searchsorted(cuts,score[support],side="right")
    diag = {}
    for arm, values in by_arm.items():
        pts = []
        for q in range(4):
            area_q = quartile == q
            near = values[close & area_q]
            far = values[~close & area_q]
            if len(near) and len(far):
                diff = near[:,None]-far[None]
                pts.append(dict(with_reference_proximity=len(near),other_candidates=len(far),wins=int((diff>0).sum()),
                                ties=int((diff==0).sum()),comparison_pairs=int(diff.size)))
            else:
                pts.append(dict(with_reference_proximity=len(near),other_candidates=len(far),comparison_pairs=0))
        diag[arm] = pts
    summary.update(exact_common_chart_clipped_geodesic_km2=area, reference={k:len(v) for k,v in refs.items()},
        matched_one_to_one=table, inspected_independent_match_cells=len(table)*len(NAMES)*3*len(prior.GATES),
        reproduced_original_match_cells=len(table)*3*len(prior.GATES),
        all_fixed_candidate_match_ceiling={rule:cross_check_association(xy, rows) for rule,rows in refs.items()},
        candidate_proximity_controls_in_original_score_quartiles=diag)
    return summary


def run():
    predictions = {day:candidate_orders(day) for day in prior.DAYS}
    print("Both candidate banks rebuilt and ranked before reference scoring.", flush=True)
    days = {day:evaluate(day, plan) for day,plan in predictions.items()}
    for day, v in days.items():
        print(day, v["fixed_candidates_after_120m"], v["with_complete_256"],
            {arm:w["cap20"]["120"] for arm,w in v["matched_one_to_one"]["bracket60"].items()}, flush=True)
    report = dict(days=days, rank_mix=WEIGHT, positions_held_fixed_across_all_arms=True,
                  source_new_download_bytes=0, raw_signal_ordinary_cache_only=True,
                  formal_confirmation="unscored", true_false_alarm_density=None, matches_only_to_qualified_broadcast_reference=True)
    (HERE/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    run()


