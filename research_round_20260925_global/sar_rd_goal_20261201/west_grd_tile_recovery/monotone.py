"""Bound monotone fusion of RD scores and tile-recovered GRD peak contrast."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

from study_edge import HERE, LATE, PUBLIC, SCOPES, audit, original, read_bank, save, scene_for, two_dates

sys.path.insert(0, str(PUBLIC))
from west_joint_threshold_ceiling.audit import (EXPLICIT, IGNORE, SHIP, UNKNOWN, Scene,
                                                  dominance_at, dominance_costs, dominance_minimum_for)

ROLES = {"explicit_nonship": EXPLICIT, "ignored": IGNORE, "unmatched": UNKNOWN}


def evidence(data, project, day, scope, layer, use_catalogue):
    bank = read_bank(data, project, day, scope)
    origin = audit.origin(data, day, original(data, day, "full"))
    truth = audit.references(project, data, day, origin)[scope]
    matches = scene_for(bank.calls, truth, origin)
    # A separate monotone raw-only score is allowed for unsupported rows.
    ok = bank.ready[layer]
    keep = ~two_dates(project, matches.positions) if use_catalogue else np.ones(len(ok), dtype=bool)
    ids = {j: i for i, j in enumerate(sorted(matches.ship_ids))}
    rows = [matches.neighbors[i] for i in np.flatnonzero(keep)]
    roles = np.array([SHIP if neighbors else ROLES[other] for neighbors, other in rows])
    poss = tuple(tuple(ids[j] for j in neighbors) for neighbors, _ in rows)
    return Scene(day=day, rd=bank.calls[keep, 0], focused={"measured": bank.peak[layer][keep]},
                 complete=ok[keep], kind=roles, neighbors=poss, ships=len(ids), area=0.,
                 coords=None, refs=None, affine=None, inverse=None)


def summary(scenes, target, budget):
    shared = dominance_costs(scenes, "measured", "separate_rd_fallback")
    by_day = [dominance_costs([scene], "measured", "separate_rd_fallback") for scene in scenes]
    full = [dominance_at(shared, k) for k in range(budget + 1)]
    independent = max(dominance_at(by_day[0], k) + dominance_at(by_day[1], budget - k)
                      for k in range(budget + 1))
    return dict(max_ship_upper_by_extra_allowance=full,
                minimum_extra_lower_at_recall80=dominance_minimum_for(shared, target),
                independently_selected_by_date_max_ship_upper=independent)


def run(data, project, output):
    lock = audit.read(HERE / "lock.json")
    assert not lock["late_labels_before_lock"] and not lock["formal_confirmation_scored"]
    result = {}
    for scope, (area, ships) in SCOPES.items():
        target, budget = (4 * ships + 4) // 5, int(area // 1000)
        cases = {}
        for layer in ("guard3", "guard1", "halo"):
            for include in (False, True):
                scenes = [evidence(data, project, d, scope, layer, include) for d in LATE]
                assert sum(s.ships for s in scenes) == ships
                explicit = [replace(scene, kind=np.where(scene.kind == UNKNOWN, IGNORE, scene.kind)) for scene in scenes]
                cases[f"{layer}_{'catalogue' if include else 'uncensored'}"] = dict(
                    benchmark=summary(scenes, target, budget), explicit_only=summary(explicit, target, budget))
        result[scope] = dict(ships=ships, target=target, budget=budget, cases=cases)
    save(output, dict(two_scores=["original_RD", "current_GRD_peak_vs_ring_db"],
                      known_history_applied_as_fixed_gate_in_catalogue_arms=True,
                      lower_bound_omits_duplicate_and_cross_ship_cost_union=True,
                      missing_has_independent_raw_only_rule=True,
                      late_truth_diagnostic=True, formal_confirmation_scored=False, scopes=result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    a = p.parse_args()
    path = HERE / "monotone.json"
    before = path.read_bytes() if path.is_file() else None
    run(a.data, a.project, path)
    if before is not None:
        assert path.read_bytes() == before

