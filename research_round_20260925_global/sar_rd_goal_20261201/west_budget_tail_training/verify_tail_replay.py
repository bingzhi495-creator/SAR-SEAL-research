"""Independently evaluate the signed residual and exact score-group budgets."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from train_tail import ARMS, BOUND, HERE, model

EARLY = ("20200719", "20200724")
LATER = ("20200824", "20200910")
NOMINAL_AREA = {
    "full_supported": "full", "full_nominal": "full",
    "external_supported": "sub", "external_nominal": "sub",
}
FALSE_ROLES = ("explicit_nonship", "unmatched", "duplicate")
NAMES = ("ordinary", *ARMS)
TOL = 2e-6


def get(name):
    return json.loads((HERE / name).read_text(encoding="utf-8-sig"))


def score_single(z, weights, prefix):
    """Float64 forward pass using a separate dot product for each hidden unit."""
    hidden = np.stack([np.tanh(np.sum(z * weight, axis=1) + bias) for weight, bias in
                       zip(weights[prefix+"layer0_weight"], weights[prefix+"layer0_bias"],
                           strict=True)], axis=1)
    return BOUND * np.tanh(np.sum(hidden * weights[prefix+"layer1_weight"][0], axis=1)
                           + weights[prefix+"layer1_bias"][0])


def replay_case(data, day, scope, archive, weights, seeds):
    base = archive["ordinary"]
    np.testing.assert_array_equal(base, model.original(day, data, scope))
    source = data/model.prior.prior.HERE.name/f"{day}_features.npz"
    with np.load(source, allow_pickle=False) as features:
        measured = features[scope+"_features"][:, :24]
    raw = np.column_stack((base[:,0], measured)).astype("f4")
    x = np.clip((raw.astype("f8") - weights["center"]) / weights["scale"], -5, 5)
    index = {tuple(xy): i for i,xy in enumerate(base[:,1:])}
    assert len(index) == len(base)
    result = {}
    for arm in ARMS:
        change = np.mean([score_single(x, weights, f"{arm}_{seed}_") for seed in seeds], axis=0)
        ranked = archive[arm]
        assert len(ranked) == len(base) and np.all(ranked[:-1,0] >= ranked[1:,0])
        perm = np.array([index[tuple(xy)] for xy in ranked[:,1:]], dtype=int)
        assert len(np.unique(perm)) == len(base)
        observed = ranked[:,0] - base[perm,0]
        assert np.max(abs(observed)) <= BOUND + 1e-7
        delta = np.max(abs(base[perm,0] + change[perm] - ranked[:,0]))
        assert delta < TOL
        gaps = ranked[:-1,0] - ranked[1:,0]
        actual = ranked[:,0]
        expected = base[perm,0] + change[perm]
        far_inversion = np.count_nonzero((gaps > 2*TOL) & (expected[:-1] < expected[1:]))
        assert far_inversion == 0
        result[arm] = dict(candidates=len(base), max_abs_scoring_difference=float(delta),
                           signed_range=[float(observed.min()), float(observed.max())],
                           exact_adjacent_score_ties=int((gaps == 0).sum()),
                           adjacent_distinct_scores_within_2e_6=int(((gaps > 0)&(gaps < TOL)).sum()))
    return result


def count_at(values, marks, cutoff):
    return Counter(marks[values >= cutoff])


def verify_metrics(expected, tally, ships, area):
    assert Counter(expected["breakdown"]) == tally
    hits = tally["tp"]
    extras = sum(tally[v] for v in FALSE_ROLES)
    assert (expected["tp"], expected["fp"], expected["fn"]) == (hits, extras, ships-hits)
    assert abs(expected["fp_per_1000_km2"] - extras*1000/area) <= 1e-10
    assert abs(expected["recall"] - hits/ships) <= 1e-12
    if hits + extras:
        assert abs(expected["precision"] - hits/(hits+extras)) <= 1e-12
    return hits, extras


def verify_groups(expected, values, marks, ships, area):
    order = np.argsort(-values, kind="stable")
    values, marks = values[order], marks[order]
    groups = np.r_[np.flatnonzero(values[:-1] != values[1:]), len(values)-1]
    hits = np.cumsum(marks == "tp")[groups]
    extras = np.cumsum(np.isin(marks, FALSE_ROLES))[groups]
    exact_budget = math.floor(area/1000)
    allowed = (extras <= exact_budget)
    compatible = allowed & (10*hits >= 9*(hits+extras)) & (hits+extras > 0)
    assert expected["max_tp_at_area_budget"] == int(hits[allowed].max(initial=0))
    assert expected["maximum_possible_hits_at_all_emitted_calls"] == hits[-1]
    assert expected["candidates"] == len(values)
    assert expected["largest_recall_at_precision90_density1"] == hits[compatible].max(initial=0)/ships
    first = np.flatnonzero(5*hits >= 4*ships)
    if len(first):
        diag = expected["first_group_at_recall80"]
        at = first[0]
        assert diag["threshold"] == values[groups[at]]
        verify_metrics(diag, Counter(marks[:groups[at]+1]), ships, area)
    else:
        assert expected["first_group_at_recall80"] is None
    assert expected["any_joint_p90_r80_d1"] == bool(np.any(compatible & (5*hits >= 4*ships)))
    return dict(exact_score_groups=len(groups), tied_rows=len(values)-len(groups),
                area_budget=exact_budget)


def verify(data):
    cache = data/HERE.name
    report = get("training.json")
    pooled = get("pooled.json")
    thresholds = get("thresholds.json")["locks"]
    common = get("common_cutoff.json")
    all_marks = {scope:{m: [] for m in NAMES} for scope in pooled}
    replays = {}
    with np.load(cache/"weights.npz", allow_pickle=False) as w:
        for day in (*EARLY, *LATER):
            late = day in LATER
            refs, aff, inv = model.SCORE.reference_sets(day, data) if late else (None,None,None)
            local = replays[day] = {}
            for case in (("full","sub") if late else ("full",)):
                suffix = "" if case == "full" else "_sub"
                with np.load(cache/f"{day}{suffix}_calls.npz", allow_pickle=False) as arr:
                    local[case] = replay_case(data, day, case, arr, w, report["seeds"])
                    if not late:
                        continue
                    for scope, bank in NOMINAL_AREA.items():
                        if bank != case:
                            continue
                        reference, surface = refs[scope]
                        ships = sum(k == "ship" for k,_ in reference)
                        for arm in NAMES:
                            calls = arr[arm]
                            marks = model.SCORE.mark(calls, reference, aff, inv)
                            values = np.array([s for s,_ in marks])
                            states = np.array([k for _,k in marks])
                            np.testing.assert_array_equal(values, calls[:,0])
                            all_marks[scope][arm].append((values, states, ships, surface))
                            if scope in common["by_day"][day]:
                                expected = common["by_day"][day][scope][arm]
                                verify_metrics(expected, count_at(values,states,common["old_cutoff"]),
                                               ships, surface)
    metrics_checked = 0
    groups = {}
    for scope, models in all_marks.items():
        group = groups[scope] = {}
        for arm, runs in models.items():
            values = np.concatenate([v for v,_,_,_ in runs])
            states = np.concatenate([s for _,s,_,_ in runs])
            ships = sum(n for _,_,n,_ in runs)
            area = sum(a for _,_,_,a in runs)
            assert ships == pooled[scope]["ships"] and abs(area-pooled[scope]["area_km2"]) < 1e-10
            expected = pooled[scope]["models"][arm]
            for point, line in expected["locked"].items():
                threshold = thresholds[arm][point]
                if threshold is None:
                    assert line is None
                else:
                    assert line["threshold"] == threshold
                    verify_metrics(line, count_at(values,states,threshold), ships, area)
                    metrics_checked += 1
            if scope in common["results"]:
                verify_metrics(common["results"][scope][arm],
                    count_at(values,states,common["old_cutoff"]), ships, area)
                metrics_checked += 1
            group[arm] = verify_groups(expected["ranking"], values, states, ships, area)
    case_arms = [x for day in replays.values() for case in day.values() for x in case.values()]
    total = sum(a["candidates"] for a in case_arms)
    error = max(a["max_abs_scoring_difference"] for a in case_arms)
    result = dict(independent_signed_scores_checked=total, max_abs_signed_score_difference=error,
                  recorded_pooled_working_points_checked=metrics_checked,
                  recorded_per_day_common_cutoff_points_checked=2*2*len(NAMES),
                  decisions_use_saved_exact_threshold_and_scores=True,
                  unknown_is_unmatched_in_budget_counts=True, source_geometry="ordinary existing matcher",
                  thresholds="unchanged input, inclusive exact comparison",
                  signed_scores=replays, pooled_groups=groups)
    (HERE/"verification.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(dict(scores=total, max_error=error, verified_points=metrics_checked), flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    verify(cli.parse_args().data)

