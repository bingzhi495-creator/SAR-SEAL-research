"""Favorable capacity on candidates touched by a recurrent-echo decrement."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / "west_grd_tile_recovery"), str(PUBLIC)]
from study_edge import LATE, ORIGINAL_HIGH, SCOPES, adjust, audit, original, save, scene_for, two_dates
from sites_bank import read_bank
from west_facility_conditional.catalog_ceiling import EXTRA_POLICIES, catalog_ceiling
from west_native_window_transfer.bounds import CandidateBank

HISTORY = ("two_history", "four_history", "rotated_history")


def summary(ceiling, target):
    point = next((p for p in ceiling["minimum_extra_curve"] if p["ships"] >= target), None)
    if point is not None:
        point["minimum_extra"] = sum(point["mandatory_roles"][s] for s in EXTRA_POLICIES["benchmark"])
    return dict(at_recall80=point, at_cutoffs=ceiling["frozen"],
                reachable_under_budget=ceiling["retrospective"]["benchmark"],
                editable=ceiling["bank_geometry"])


def bounds(banks, caps, target, budget, cutoffs):
    protected = {day: np.zeros_like(bank.adjustable) for day, bank in banks.items()}
    return {name: summary(catalog_ceiling(banks, protected, budget, cutoffs, maximum_decrement=limit), target)
            for name, limit in (("candidate_decrement_limit", caps), ("unlimited_on_edited_candidates", np.inf))}


def run(data, project, lock_path, output):
    lock = audit.read(lock_path)
    assert lock["late_labels_before_lock"] is False and lock["formal_confirmation_scored"] is False
    threshold = lock["fixed_width_early_high"]["1.0"]["catalogue_base_current"]["threshold"]
    cutoffs = dict(original_rd=ORIGINAL_HIGH, frozen_single_current=threshold)
    out = {}
    for scope, (area, n) in SCOPES.items():
        by_arm = {name: {} for name in HISTORY}
        caps = {name: {} for name in HISTORY}
        detail = {}
        for day in LATE:
            calls, penalties, _ = read_bank(data, project, day, scope)
            np.testing.assert_array_equal(calls, original(data, day, scope))
            origin = audit.origin(data, day, original(data, day, "full"))
            truth = audit.references(project, data, day, origin)[scope]
            scene = scene_for(calls, truth, origin)
            catalogue = two_dates(project, scene.positions)
            keep = ~catalogue
            baseline = adjust(calls, penalties, catalogue, "catalogue_base_current", 1.)[:, 0].astype(float)
            neighbors = tuple(scene.neighbors[i] for i in np.flatnonzero(keep))
            day_rows = {}
            for name in HISTORY:
                corrected = adjust(calls, penalties, catalogue, "catalogue_" + name, 1.)[:, 0].astype(float)
                delta = baseline - corrected
                assert np.all(delta >= 0.)
                touched = delta > 0.
                by_arm[name][day] = CandidateBank(baseline, touched, neighbors, len(truth))
                caps[name][day] = delta
                day_rows[name] = dict(admitted=int(keep.sum()), actually_edited=int(touched.sum()),
                                      edited_at_baseline_threshold=int((touched & (baseline >= threshold)).sum()),
                                      could_cross_frozen_threshold=int(((baseline >= threshold) &
                                                                        (corrected < threshold)).sum()))
            detail[day] = day_rows
        target, budget = (4 * n + 4) // 5, int(area // 1000)
        out[scope] = dict(area_km2=area, reference_ships=n, target=target, extra_budget=budget,
                          edited=detail, arms={name: bounds(by_arm[name], caps[name], target, budget, cutoffs)
                                               for name in HISTORY})
    save(output, dict(july_lock_sha256=sha256(audit.ordinary(lock_path).read_bytes()).hexdigest(),
                      width=1., baseline="catalogue_base_current", frozen_threshold=threshold,
                      catalogue_veto_fixed=True, optimistic_late_truth_diagnostic=True,
                      suppress_only=True, formal_confirmation_scored=False, scopes=out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    p.add_argument("--lock", type=Path, default=HERE / "lock.json")
    p.add_argument("--output", type=Path, default=HERE / "capacity.json")
    a = p.parse_args()
    run(a.data, a.project, a.lock, a.output)
