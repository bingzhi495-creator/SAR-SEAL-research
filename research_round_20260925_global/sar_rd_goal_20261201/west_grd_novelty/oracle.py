"""Assess the most favorable detectable recall with the observed three-pass coverage."""
import argparse
from pathlib import Path
import sys

import numpy as np

from study_change import HERE, LATE, ORIGINAL_HIGH, PUBLIC, SCOPES, STRICT, audit
from study_change import original, reform, save, scene_for, two_dates
sys.path.insert(0, str(PUBLIC))
from west_facility_conditional.catalog_ceiling import catalog_ceiling
from west_native_window_transfer.bounds import CandidateBank


def summarize(result, target):
    winner = next((row for row in result["minimum_extra_curve"] if row["ships"] >= target), None)
    if winner is not None:
        roles = winner["mandatory_roles"]
        cost = roles["unmatched"] + roles["explicit_nonship"] + roles["duplicate"]
        goal = dict(ships=winner["ships"], minimum_extra=cost, mandatory_roles=roles, threshold=winner["threshold"])
    else:
        goal = None
    old_point = result["frozen"]["original_high"]
    return dict(at_target=goal, at_original_high=old_point, best=result["retrospective"],
                adjustment_coverage=result["bank_geometry"])


def run(data, project, output):
    if audit.read(HERE / "lock.json")["late_labels_before_lock"]:
        raise ValueError("Expected early threshold selection before any late reference use")
    by_scope = {}
    for scope, (area, n) in SCOPES.items():
        cases, caps, fixed = {}, {}, {}
        for day in LATE:
            calls, ready, values, _, _ = reform(data, day, scope)
            origin = audit.origin(data, day, original(data, day, "full"))
            ref = audit.references(project, data, day, origin)[scope]
            scene = scene_for(calls, ref, origin)
            history = two_dates(project, scene.positions)
            has_persistence = values["past_persistence"] > 8.
            aligned = ready & has_persistence
            limits = {
                "known_history_alone": (history, np.inf),
                "aligned_persistence_max2": (aligned, 2.),
                "all_three_date_supported_max2": (ready, 2.),
                "history_and_aligned_max2": (history | aligned, np.where(history, np.inf, 2.)),
                "history_and_all_supported_unlimited": (history | ready, np.inf),
            }
            fixed[day] = np.zeros(len(calls), bool)
            for arm, (mask, width) in limits.items():
                cases.setdefault(arm, {})[day] = CandidateBank(calls[:, 0], mask, scene.neighbors, len(ref))
                caps.setdefault(arm, {})[day] = np.full(len(calls), width)
        target = (4 * n + 4) // 5
        points = {"original_high": ORIGINAL_HIGH, "original_strict": STRICT}
        by_scope[scope] = {name: summarize(catalog_ceiling(bank, fixed, int(area // 1000), points,
                                                          maximum_decrement=caps[name]), target)
                           for name, bank in cases.items()}
    save(output, dict(targets={k: (4 * n + 4) // 5 for k, (_, n) in SCOPES.items()}, scopes=by_scope,
                      late_truth_oracle=True, common_cutoff=True, only_lower_scores=True,
                      actual_detector=False, formal_confirmation_scored=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    run(args.data, args.project, HERE / "oracle.json")

