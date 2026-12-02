"""Compute favorable alarm bounds on unchanged West development proposals."""

import argparse
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / "west_grd_novelty"), str(PUBLIC)]
from study_change import LATE, ORIGINAL_HIGH, READ_FLOOR, SCOPES, STRICT
from study_change import audit, original, save, scene_for, two_dates
from west_facility_conditional.catalog_ceiling import EXTRA_POLICIES, catalog_ceiling
from west_native_window_transfer.bounds import CandidateBank

EDGE_VARIANTS = ("guard3", "guard1", "halo")
VARIANTS = ("prior", *EDGE_VARIANTS)
ALARM_ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
PRIOR = PUBLIC / "west_current_grd_support"


@dataclass(frozen=True)
class DailyScene:
    scores: np.ndarray
    neighbors: Sequence[tuple[Sequence[int], str]]
    reference_count: int
    history: np.ndarray
    ready: dict[str, np.ndarray]


def _summary(result, target):
    point = next((r for r in result["minimum_extra_curve"] if r["ships"] >= target), None)
    if point is not None:
        breakdown = point["mandatory_roles"]
        point = dict(ships=point["ships"], threshold=point["threshold"],
                     extra=sum(breakdown[role] for role in EXTRA_POLICIES["benchmark"]),
                     breakdown=breakdown, by_day=point["by_day"])
    return dict(at_recall80=point, best=result["retrospective"], coverage=result["bank_geometry"],
                at_original_high=result["frozen"]["raw"], at_original_strict=result["frozen"].get("strict"))


def compare_capacity(days, target, budget, cutoffs, *, diagnostic=False):
    """Use the same candidate graph, with only the editable masks and caps changing."""
    anchors = {day: np.zeros_like(row.history) for day, row in days.items()}
    have_prior = all("prior" in row.ready for row in days.values())
    caps = {day: np.where(row.history, np.inf, 2.) for day, row in days.items()}
    results = {}
    for variant in VARIANTS if have_prior else EDGE_VARIANTS:
        banks = {day: CandidateBank(row.scores, row.history | row.ready[variant],
                                    row.neighbors, row.reference_count) for day, row in days.items()}
        for family, cap in (("unlimited", np.inf), ("max2", caps)):
            result = catalog_ceiling(banks, anchors, budget, cutoffs, maximum_decrement=cap)
            results[f"history_and_{variant}_{family}"] = _summary(result, target)
    if diagnostic:
        # An editable score can move arbitrarily on either side of a cutoff.
        # A shared ceiling above every original score makes any editable match
        # admissible, then the exact lowering oracle picks the favorable subset.
        upper = np.nextafter(float(max(row.scores.max() for row in days.values())), np.inf)
        for key in ("checked_only", "including_below_read_floor"):
            banks = {}
            for day, row in days.items():
                editable = ~row.ready["halo"]
                if key == "checked_only":
                    editable &= row.scores >= READ_FLOOR
                editable |= row.history
                banks[day] = CandidateBank(np.where(editable, upper, row.scores.astype(float)), editable,
                                           row.neighbors, row.reference_count)
            ceiling = catalog_ceiling(banks, anchors, budget, cutoffs)
            results[f"diagnostic_free_reorder_missing_{key}"] = _summary(ceiling, target)
    return results


def read_edge(edge_dir, day, scope, calls):
    """Audit the complete row alignment and read-floor masks before using references."""
    with np.load(audit.ordinary(edge_dir / f"{day}_edge.npz"), allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved[f"{scope}_calls"], calls)
        masks = {}
        for variant in EDGE_VARIANTS:
            ready = saved[f"{scope}_{variant}_ready"]
            peak = saved[f"{scope}_{variant}_peak"]
            assert ready.dtype == bool and ready.shape == peak.shape == (len(calls),)
            assert np.isfinite(peak[ready]).all() and np.isnan(peak[~ready]).all()
            assert not ready[calls[:, 0] < READ_FLOOR].any()
            masks[variant] = ready
    return masks


def prior_ready(data, day, scope, calls):
    with np.load(audit.ordinary(data / PRIOR.name / f"{day}_current.npz"), allow_pickle=False) as prior:
        np.testing.assert_array_equal(prior[f"{scope}_calls"], calls)
        ready = prior[f"{scope}_ready"]
        assert ready.dtype == bool and ready.shape == (len(calls),)
        assert not ready[calls[:, 0] < READ_FLOOR].any()
        return ready


def _coverage(row, marked):
    raw = [(role, idx) for z, role, _, idx in marked if z >= ORIGINAL_HIGH]
    checked = row.scores >= READ_FLOOR
    missing = ~row.ready["halo"]
    counts = dict(candidates=len(row.scores), checked=int(checked.sum()),
                  original_high=len(raw), history_locations=int(row.history.sum()),
                  missing_after_halo=int(missing.sum()), checked_missing_after_halo=int((missing & checked).sum()),
                  missing_with_history=int((missing & row.history).sum()))
    reference = "prior" if "prior" in row.ready else "guard3"
    prior = row.ready[reference]
    coverage = {}

    def roles(mask):
        observed = Counter(role for role, idx in raw if mask[idx])
        return {role: observed[role] for role in ALARM_ROLES}

    for name, ready in row.ready.items():
        new = ready & ~prior
        lost = prior & ~ready
        at_high = roles(ready)
        coverage[name] = dict(ready=int(ready.sum()), ready_at_original_high=sum(at_high.values()),
                              original_high_by_role=at_high, newly_ready_vs_comparator=int(new.sum()),
                              lost_vs_comparator=int(lost.sum()), new_at_original_high_by_role=roles(new),
                              lost_at_original_high_by_role=roles(lost))
    return dict(**counts, coverage_comparator=reference, variants=coverage)


def _check_prior(arms, reference, variant):
    comparison = {}
    for family in ("unlimited", "max2"):
        actual = arms[f"history_and_{variant}_{family}"]
        expected = reference["methods"][f"history_and_current_{family}"]
        point = actual["at_recall80"]
        matching_point = {k: v for k, v in point.items() if k != "by_day"} if point else None
        comparison[family] = dict(published_at_recall80=expected["at_recall80"],
                                  same_recall80_breakdown=matching_point == expected["at_recall80"],
                                  same_budget_and_precision_ceiling=actual["best"] == expected["best"],
                                  same_original_high=actual["at_original_high"] == expected["at_original_high"])
    return comparison


def run(data, project, edge_dir, lock_path, output):
    lock_file = audit.ordinary(lock_path)
    lock = audit.read(lock_file)
    assert lock["late_labels_before_lock"] is False and lock["formal_confirmation_scored"] is False
    reference = audit.read(PRIOR / "oracle.json")["scopes"]
    reference_coverage = audit.read(PRIOR / "results.json")["scopes"]
    have_prior = all((data / PRIOR.name / f"{day}_current.npz").is_file() for day in LATE)
    results = {}
    for scope, (area, count) in SCOPES.items():
        days, coverage, guard3_coverage_checks = {}, {}, {}
        total_ships = 0
        for day in LATE:
            calls = original(data, day, scope)
            masks = read_edge(edge_dir, day, scope, calls)
            if have_prior:
                masks["prior"] = prior_ready(data, day, scope, calls)
            origin = audit.origin(data, day, original(data, day, "full"))
            truth = audit.references(project, data, day, origin)[scope]
            scene = scene_for(calls, truth, origin)
            history = two_dates(project, scene.positions)
            row = DailyScene(calls[:, 0], scene.neighbors, len(truth), history, masks)
            days[day] = row
            coverage[day] = _coverage(row, scene.mark(calls))
            old = reference_coverage[scope]["daily"][day]
            guard3 = coverage[day]["variants"]["guard3"]
            guard3_coverage_checks[day] = dict(
                same_ready=guard3["ready"] == old["coverage"]["single_current"],
                same_ready_at_original_high=guard3["ready_at_original_high"] == old["coverage"]["single_current_high"],
                same_ready_at_original_high_by_role=all(
                    guard3["original_high_by_role"][role] == old["original_high_by_role"].get(role, {}).get("new_ready", 0)
                    for role in ALARM_ROLES))
            total_ships += len(scene.ship_ids)
        assert total_ships == count
        target, budget = (4 * count + 4) // 5, int(area // 1000)
        cutoffs = {"raw": ORIGINAL_HIGH, "strict": STRICT}
        arms = compare_capacity(days, target, budget, cutoffs, diagnostic=True)
        comparison = dict(prior_bitmaps_available=have_prior, guard3_coverage=guard3_coverage_checks,
                          guard3_ceiling=_check_prior(arms, reference[scope], "guard3"))
        if have_prior:
            comparator = _check_prior(arms, reference[scope], "prior")
            assert all(comparator[family][key] for family in comparator for key in (
                "same_recall80_breakdown", "same_budget_and_precision_ceiling", "same_original_high"))
            comparison["prior_ceiling"] = comparator
        results[scope] = dict(area_km2=area, ship_references=count, needs=target, budget=budget,
                              daily=coverage, methods=arms, comparison_with_prior_current_grd=comparison)
    save(output, dict(july_lock_sha256=sha256(lock_file.read_bytes()).hexdigest(),
                      late_truth_oracle=True, proposals_unchanged=True,
                      oracle_uses_best_one_to_one_assignment=True, practical_arms_lower_only=True,
                      diagnostic_raises_and_lowers_missing_candidates=True,
                      formal_confirmation_scored=False, scopes=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--edge-dir", type=Path)
    parser.add_argument("--lock", type=Path, default=HERE / "lock.json")
    parser.add_argument("--output", type=Path, default=HERE / "capacity.json")
    options = parser.parse_args()
    run(options.data, options.project, options.edge_dir or options.data / HERE.name,
        options.lock, options.output)
