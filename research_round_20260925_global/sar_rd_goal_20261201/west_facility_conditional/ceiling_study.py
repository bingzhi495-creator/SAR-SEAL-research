"""Replay exact best-case catalogue-only suppression with a frozen outer candidate bank."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from model import HARD, HERE, NEAR, PUBLIC, audit, distance_weight, read_bank
from study import RAW, SCOPES, STRICT, original, save, scene_for
from catalog_ceiling import catalog_ceiling
from history import two_dates
from west_native_window_transfer.bounds import CandidateBank


def select_frontier(at_least, reports):
    head = next((r for r in reports if r["ships"] >= at_least), None)
    if head is None:
        return None
    kind = head["mandatory_roles"]
    return dict(ships=head["ships"], threshold=head["threshold"], extra_by_role=kind,
                benchmark_extra=kind["explicit_nonship"] + kind["unmatched"] + kind["duplicate"])


def run(data, project, lock_path):
    lock = audit.read(lock_path)
    assert lock["no_late_labels_before_lock"]
    checks = {}
    for scope, (area, ships) in SCOPES.items():
        inputs, near_ships = {}, {}
        for day in audit.DAYS:
            origin = audit.origin(data, day, original(data, day, "full"))
            ref = audit.references(project, data, day, origin)[scope]
            read = read_bank(data, day, scope)
            scene = scene_for(read.calls, ref, origin)
            pairs = [j for score, role, _, j in scene.mark(read.calls)
                     if score >= RAW and role == "tp" and read.distance[j] <= HARD]
            true = np.zeros(len(read.calls), bool)
            true[pairs] = True
            near_ships[day] = true
            inputs[day] = (read, scene, len(ref), two_dates(project, scene.positions))
        modes = {
            "ideal_50m": (HARD, False, np.inf, False), "ideal_120m": (NEAR, False, np.inf, False),
            "tapered_120m_maximum_tested": (NEAR, False, 4., False),
            "ideal_50m_preserve_original_nearby_ship_alarms": (HARD, True, np.inf, False),
            "ideal_union_120m_and_two_day_history": (NEAR, False, np.inf, True),
        }
        fit = {}
        capture = (4 * ships + 4) // 5
        for name, (radius, protect, amplitude, include_history) in modes.items():
            pool, protected, allowed = {}, {}, {}
            for day, (bank, scene, total, history) in inputs.items():
                support = (bank.distance <= radius) | (history & include_history)
                pool[day] = CandidateBank(bank.calls[:, 0], support, scene.neighbors, total)
                protected[day] = near_ships[day] if protect else np.zeros(len(bank.calls), dtype=bool)
                if np.isfinite(amplitude):
                    allowed[day] = distance_weight(bank.distance) * amplitude
            stats = catalog_ceiling(pool, protected, int(area // 1000), {"original_strict": STRICT, "original_high": RAW},
                                    retain_anchors_at=RAW if protect else None,
                                    maximum_decrement=allowed if np.isfinite(amplitude) else np.inf)
            stats["at_target_recall"] = select_frontier(capture, stats.pop("minimum_extra_curve"))
            stats["maximum_tested_width"] = amplitude if np.isfinite(amplitude) else None
            stats["modified_radius_m"] = radius
            stats["history_neighbourhood_also_adjustable"] = include_history
            fit[name] = stats
        checks[scope] = dict(ships=ships, target_count=capture, area_km2=area, budget=int(area // 1000), cases=fit)
    return dict(calibration_lock_sha256=sha256(audit.ordinary(lock_path).read_bytes()).hexdigest(),
                original_candidate_ranks_remain_outside_catalogue=True,
                scores_can_only_decrease=True, late_truth_ideal_upper_bound=True,
                catalogue_an_independent_ground_truth=False, formal_confirmation_scored=False,
                scopes=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(args.data, args.project, HERE / "lock.json")
    output = HERE / "ceiling.json"
    if not args.check:
        save(output, result)
    else:
        assert audit.ordinary(output).read_text(encoding="utf8") == json.dumps(result, indent=2, allow_nan=False) + "\n"
