"""Find the retrospective capacity of one-sided logit adjustments."""

import argparse
from collections import Counter
from functools import cache
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
AMPLITUDES = (0., .125, .25, .5, 1., 2.)
sys.path.insert(0, str(PUBLIC))
from west_native_window_transfer.bounds import CandidateBank, _max_ship_matches


def _last_true(length, predicate):
    lo, hi = 0, length + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if predicate(mid):
            lo = mid
        else:
            hi = mid
    return lo


def _count(banks, selected):
    roles = Counter()
    daily = {}
    for day, bank in banks.items():
        keep = selected[day]
        hits = _max_ship_matches(bank, keep)
        daily[day] = hits
        for i in np.flatnonzero(keep):
            ships, other = bank.neighbors[i]
            roles["ship_compatible" if len(ships) else other] += 1
    matches = sum(daily.values())
    extra = dict(explicit_nonship=roles["explicit_nonship"], unmatched=roles["unmatched"],
                 duplicate=roles["ship_compatible"] - matches)
    return matches, daily, extra


def analyze(banks, budget, target, amplitudes=AMPLITUDES):
    """Bound attainable hits with independent scores in [original - amplitude, original].

    At a threshold, forced calls have score lower bound at least the threshold and
    eligible calls have score upper bound at least the threshold. Maximum matching
    of the forced calls can extend to maximum matching of all eligible calls without
    unmatching a forced call it previously matched. An oracle can omit each extra
    optional call. This yields the exact capacity under ideal assignment, which
    bounds the original greedy judge. All selection here is retrospective.
    """
    scores = np.unique(np.concatenate([bank.scores for bank in banks.values()]))[::-1]

    @cache
    def raw_prefix(n):
        cutoff = scores[n-1] if n else np.inf
        hits, _, roles = _count(banks, {d: bank.scores >= cutoff for d, bank in banks.items()})
        return hits, sum(roles.values())

    allowed_groups = [_last_true(len(scores), lambda n: raw_prefix(n)[1] <= b)
                      for b in range(budget + 1)]

    def modes(amplitude):
        breakpoints = np.unique(np.r_[scores, scores - amplitude])
        operating = []
        for n in allowed_groups:
            boundary = float(scores[n] - amplitude) if n < len(scores) else None
            next_index = np.searchsorted(breakpoints, boundary, side="right") if boundary is not None else 0
            cutoff = breakpoints[next_index] if next_index < len(breakpoints) else np.inf
            forced = {d: bank.scores - amplitude >= cutoff for d, bank in banks.items()}
            eligible = {d: bank.scores >= cutoff for d, bank in banks.items()}
            forced_matches, _, extra = _count(banks, forced)
            ships, by_day, _ = _count(banks, eligible)
            assert ships >= forced_matches and sum(extra.values()) <= len(operating)
            operating.append(dict(ships=ships, ships_by_day=by_day,
                                  unavoidable_extra=sum(extra.values()), unavoidable_extra_by_role=extra,
                                  threshold_at_breakpoint=float(cutoff) if np.isfinite(cutoff) else None,
                                  threshold_must_exceed=boundary))
        joint = [point for point in operating
                 if point["ships"] > 0 and point["ships"] >= 9 * point["unavoidable_extra"]]
        winner = max(joint, key=lambda p: (p["ships"], -p["unavoidable_extra"]), default=None)
        return dict(area=operating[-1], area_and_precision90=winner,
                    area_and_precision90_ships=winner["ships"] if winner else 0,
                    relaxed_extra_budget_endpoints=operating)

    result = {str(a): modes(a) for a in amplitudes}
    required = None
    full_pool = raw_prefix(len(scores))[0]
    if full_pool >= target:
        target_index = _last_true(len(scores), lambda n: raw_prefix(n)[0] < target)
        critical = float(scores[target_index])
        k = allowed_groups[-1]
        violating = float(scores[k]) if k < len(scores) else None
        gap = violating - critical if violating is not None else -np.inf
        boundary = max(0., gap)
        equal = modes(boundary)["area"]["ships"]
        assert (equal < target) == (gap >= 0)
        required = dict(lower_bound=boundary, need_strictly_greater=gap >= 0,
                        largest_inclusive_original_threshold_for_target=critical,
                        first_infeasible_mandatory_original_score=violating,
                        ships_at_equal_bound=equal)
    return dict(extra_budget=budget, target_ships=target, full_pool_geometric_ships=full_pool,
                minimum_for_target=required, by_amplitude=result)


def run(data, project):
    sys.path.insert(0, str(PUBLIC / "west_budget_recovery"))
    from replay import SCOPES, audit, scene_for

    def base(day, scope):
        suffix = "" if scope == "full" else "_sub"
        path = data / "paired_dense_teacher" / f"{day}{suffix}_calls.npz"
        with np.load(audit.ordinary(path), allow_pickle=False) as bank:
            return bank["ordinary"]

    origins = {d: audit.origin(data, d, base(d, "full")) for d in audit.DAYS}
    refs = {d: audit.references(project, data, d, origins[d]) for d in audit.DAYS}
    old = audit.read(PUBLIC / "rd_low_false_rank" / "width_bound.json")
    all_scopes = {}
    for scope, (area, ships) in SCOPES.items():
        banks = {}
        baseline = Counter()
        reference_ships = 0
        for day in audit.DAYS:
            calls = base(day, scope)
            scene = scene_for(calls, refs[day][scope], origins[day])
            reference_ships += len(scene.ship_ids)
            baseline.update(row[1] for row in scene.mark(calls) if row[0] >= audit.ORIG_CUT)
            banks[day] = CandidateBank(calls[:, 0], np.ones(len(calls), dtype=bool),
                                       scene.neighbors, len(scene.events))
        assert reference_ships == ships
        extra = sum(baseline[k] for k in ("explicit_nonship", "unmatched", "duplicate"))
        assert (baseline["tp"], extra) == {"full": (136, 631), "sub": (27, 59)}[scope]
        summary = analyze(banks, int(area // 1000), (4 * ships + 4) // 5)
        previous = old[audit.SCOPES[scope]]["benchmark"]
        assert summary["minimum_for_target"]["lower_bound"] >= previous["strict_width_boundary"]
        for amplitude, row in summary["by_amplitude"].items():
            if amplitude in previous["upper_at_width"]:
                assert row["area"]["ships"] <= previous["upper_at_width"][amplitude]["total"]
        all_scopes[scope] = dict(area_km2=area, reference_ships=ships,
                                 original_candidates_by_day={d: len(b.scores) for d, b in banks.items()},
                                 original_frozen_matches_and_extra=[baseline["tp"], extra],
                                 prior_relaxed_strict_width_boundary=previous["strict_width_boundary"], **summary)
    return dict(scopes=all_scopes, retrospective_ideal_assignment=True,
                prior_additive_width_equivalent_up_to_global_score_shift=True,
                formal_confirmation_scored=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = json.dumps(run(args.data, args.project), indent=2, allow_nan=False) + "\n"
    target = HERE / "decrement_bound.json"
    if args.check:
        assert target.read_text(encoding="utf8") == report
    else:
        target.write_text(report, encoding="utf8")
