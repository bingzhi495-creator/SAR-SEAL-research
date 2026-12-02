"""Transfer fixed low-extra-alarm thresholds between ordinary Newark surveys."""

import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE = Path(__file__).resolve().parent
ARMS = ("absolute_z", "original_percentile", "window_energy", "energy_plus_curvature")
DAYS = ("23", "28")
GATE = 120.


def counts(scores, relation, threshold):
    admitted = scores >= threshold
    graph = relation[:, admitted]
    alarms = int(admitted.sum())
    matched = int(np.count_nonzero(maximum_bipartite_matching(
        csr_matrix(graph), perm_type="column") >= 0)) if graph.size else 0
    refs = len(relation)
    return dict(threshold=float(threshold), alarms=alarms, matched=matched, extra=alarms - matched,
                known_reference_precision=matched / alarms if alarms else None,
                known_reference_recall=matched / refs if refs else None)


def prefix_scan(scores, relation):
    assert len(scores) > 0 and np.isfinite(scores).all()
    assert relation.shape[1] == len(scores)
    unique = np.unique(scores)[::-1]
    all_levels = np.r_[np.nextafter(unique[0], np.inf), unique]
    points = [counts(scores, relation, level) for level in all_levels]
    assert np.all(np.diff([p["matched"] for p in points]) >= 0)
    assert np.all(np.diff([p["extra"] for p in points]) >= 0)
    assert points[0]["alarms"] == 0 and points[-1]["alarms"] == len(scores)
    return points


def choose_lock(points, budget, require_precision=True):
    feasible = [p for p in points if p["extra"] <= budget and
                (not require_precision or 10*p["matched"] >= 9*p["alarms"])]
    return max(feasible, key=lambda p: (p["matched"], -p["extra"], p["threshold"]))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scores_before_references(curvature, phase, day):
    context, xy, raw_z, _, ranked, _, qa = curvature.order_before_references(phase, day)
    assert qa["fixed_candidates"] == qa["complete_real256"]
    sources = dict(absolute_z=raw_z, original_percentile=ranked["original"],
                   window_energy=ranked["window_energy"],
                   energy_plus_curvature=ranked["energy_plus_curvature"])
    return context, xy, sources, qa


def attach(phase, plan, day, old):
    ctx, xy, all_scores, qa = plan
    ctx, area = phase.prior.attach_reference_geometry(ctx)
    references = phase.prior.source_refs(ctx)["bracket60"]
    relation = phase.geodist(references, xy) <= GATE
    assert np.isclose(area, old[day]["exact_exposure_km2"], rtol=0, atol=1.e-10)
    assert len(references) == old[day]["reference"]["bracket60"]
    required_matches = (4*len(references) + 4)//5
    budget = int(area // 1000)

    def audit(score, point):
        valid = score >= point["threshold"]
        historical = phase.cross_check_association(xy[valid], references)
        assert historical[str(int(GATE))] == point["matched"]
        assert int(valid.sum()) == point["alarms"]

    own = {}
    for arm in ARMS:
        score = all_scores[arm]
        complete = prefix_scan(score, relation)
        frozen = choose_lock(complete, budget)
        one = choose_lock(complete, 1, require_precision=False)
        target = min((p for p in complete if p["matched"] >= required_matches),
                     key=lambda p: (p["extra"], -p["threshold"]), default=None)
        entire = complete[-1]
        assert entire["matched"] == old[day]["all_fixed_candidate_ceiling"]["bracket60"]["120"]
        for p in (frozen, one, target, entire):
            if p is not None:
                audit(score, p)
        own[arm] = dict(calibration_if_this_day=frozen,
                        posthoc_maximum_matches_with_one_extra=one,
                        posthoc_minimum_extra_at_recall80=target,
                        all_candidates=entire, evaluated_distinct_levels=len(complete))
    summary = dict(n_fixed_candidates=len(xy), n_measured_256=qa["complete_real256"], area_km2=area,
                   allowable_extra=budget, reference_count=len(references),
                   matches_for_recall80=required_matches, all_thresholds=own)
    return dict(summary=summary, scores=all_scores, relation=relation, audit=audit)


def transfer(calibration, test):
    output = {}
    for arm in ARMS:
        a = calibration["summary"]["all_thresholds"][arm]["calibration_if_this_day"]
        score = test["scores"][arm]
        point = counts(score, test["relation"], a["threshold"])
        test["audit"](score, point)
        p = point["known_reference_precision"]
        r = point["known_reference_recall"]
        ok = (p is not None and p >= .9 and r is not None and r >= .8 and
              point["extra"] <= test["summary"]["allowable_extra"])
        output[arm] = dict(frozen_threshold=a["threshold"], calibration=a, heldout=point,
                           jointly_meets_reference_benchmark=ok)
    return output


def run():
    phase = load_module("newark_pulse_inputs", HERE.parent/"newark_pulse_phase_link"/"experiment.py")
    curvature = load_module("newark_curvature_policy", HERE.parent/"newark_phase_curvature"/"experiment.py")
    planned = {day:scores_before_references(curvature, phase, day) for day in DAYS}
    old = phase.prior.READ(HERE.parent/"newark_phase_curvature"/"results.json")["days"]
    day23 = attach(phase, planned["23"], "23", old)
    # The 23 Jan lock is now fixed before the 28 Jan references are opened.
    day28 = attach(phase, planned["28"], "28", old)
    primary, reverse = transfer(day23, day28), transfer(day28, day23)
    report = dict(days={d:scene["summary"] for d,scene in zip(DAYS,(day23,day28),strict=True)},
        primary_23_lock_28_heldout=primary, sensitivity_28_lock_23_heldout=reverse,
        fixed_match_distance_m=GATE, fixed_reference_qualification="existing bracket60",
        objective=dict(recall=.8, precision=.9, extra_per_1000_km2=1),
        tie_break_rule="include equal-score groups; maximize matched, then minimize extra, then largest threshold",
        extra_is_unmatched_to_qualified_references=True, true_false_alarm_density=None,
        selected_before_heldout_reference_read=True, downloaded_new_bytes=0,
        formal_confirmation="unscored")
    (HERE/"results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",encoding="utf8")
    for k,direction in (("23 to 28",primary),("28 to 23",reverse)):
        print(k, {a:[v["frozen_threshold"], (v["heldout"]["matched"],v["heldout"]["extra"])]
                  for a,v in direction.items()}, flush=True)


if __name__ == "__main__":
    run()


