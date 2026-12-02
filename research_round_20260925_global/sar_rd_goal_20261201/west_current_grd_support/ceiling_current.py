"""For the matched proposal list, compare old and current-only coverage ceilings."""
import argparse
from pathlib import Path
import sys

import numpy as np

from study_current import HERE, LATE, ORIGINAL_HIGH, PUBLIC, SCOPES, STRICT
from study_current import audit, current_inputs, original, save, scene_for, two_dates
sys.path.insert(0, str(PUBLIC))
from west_facility_conditional.catalog_ceiling import catalog_ceiling
from west_native_window_transfer.bounds import CandidateBank


def slim(ceiling, target):
    at_target = next((point for point in ceiling["minimum_extra_curve"] if point["ships"] >= target), None)
    if at_target:
        extra = at_target["mandatory_roles"]
        at_target = dict(ships=at_target["ships"], threshold=at_target["threshold"], breakdown=extra,
                         extra=extra["explicit_nonship"] + extra["unmatched"] + extra["duplicate"])
    return dict(at_recall80=at_target, best=ceiling["retrospective"],
                coverage=ceiling["bank_geometry"], at_original_high=ceiling["frozen"]["original_high"])


def main(data, project, output):
    lock = audit.read(HERE / "lock.json")
    assert not lock["late_labels_before_lock"] and not lock["formal_confirmation_scored"]
    output_by_scope = {}
    for scope, (area, n) in SCOPES.items():
        bins, caps, fixed, strata = {}, {}, {}, {}
        for day in LATE:
            dataset = current_inputs(data, project, day, scope)
            calls = dataset.calls
            origin = audit.origin(data, day, original(data, day, "full"))
            truth = audit.references(project, data, day, origin)[scope]
            scene = scene_for(calls, truth, origin)
            history = two_dates(project, scene.positions)
            old, new, models = dataset.old_ready, dataset.ready, dataset.pair_ready
            # A fixed row in the no-raster arm can change only if it has catalogue support.
            arm_spec = {
                "history_and_old_unlimited": (history | old, np.inf),
                "history_and_current_unlimited": (history | new, np.inf),
                "history_and_current_max2": (history | new, np.where(history, np.inf, 2.)),
                "history_and_pair_max2": (history | models, np.where(history, np.inf, 2.)),
                "history_and_union_unlimited": (history | old | new, np.inf),
                "current_only_max2": (new, 2.),
            }
            fixed[day] = np.zeros(len(calls), bool)
            raw = scene.mark(calls)
            above = [(role, i) for z, role, _, i in raw if z >= ORIGINAL_HIGH]
            groups = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
            strata[day] = {role: sum(bool(new[i] and not old[i]) for k, i in above if k == role) for role in groups}
            for name, (mask, cap) in arm_spec.items():
                bins.setdefault(name, {})[day] = CandidateBank(calls[:, 0], mask, scene.neighbors, len(truth))
                caps.setdefault(name, {})[day] = np.broadcast_to(cap, (len(calls),))
        target = (4 * n + 4) // 5
        budget = int(area // 1000)
        used = {"original_high": ORIGINAL_HIGH, "original_strict": STRICT}
        arms = {name: slim(catalog_ceiling(bank, fixed, budget, used, maximum_decrement=caps[name]), target)
                for name, bank in bins.items()}
        former = audit.read(PUBLIC / "west_grd_novelty/oracle.json")["scopes"][scope]["history_and_all_supported_unlimited"]
        assert arms["history_and_old_unlimited"]["at_recall80"]["extra"] == former["at_target"]["minimum_extra"]
        output_by_scope[scope] = dict(ship_references=n, area_km2=area, budget=budget, needs=target,
                                      eligible_newly_current_at_raw_high=strata, methods=arms)
    save(output, dict(late_truth_oracle=True, original_proposal_pool_unchanged=True, formal_confirmation_scored=False,
                      scopes=output_by_scope))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    a = p.parse_args()
    target = HERE / "oracle.json"
    before = target.read_bytes() if target.is_file() else None
    main(a.data, a.project, target)
    if before is not None:
        assert target.read_bytes() == before

