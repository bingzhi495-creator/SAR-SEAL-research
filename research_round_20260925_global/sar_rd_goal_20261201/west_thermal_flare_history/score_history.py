"""Replay the preregistered distance gate at the frozen July threshold."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist

from measure import (
    CELL, DISTANCE_M, HERE, SHIFTS_RC, audit, overview, prepare, queries,
)

sys.path.insert(0, str(HERE.parent / "west_budget_recovery"))
from replay import SCOPES, checks, scene_for, snapshot, turnover


def evaluate(data, project):
    protocol = audit.ordinary(HERE / "PROTOCOL_ZH.md").read_bytes()
    if "固定工作点回放".encode() not in protocol:
        raise ValueError("Fixed replay rule must be recorded before loading references")
    expected = audit.ordinary(HERE / "coverage.json").read_bytes()
    original_coverage = json.loads(expected)
    cal = audit.read(HERE.parent / "rd_area_tail_calibration" / "thresholds.json")
    cut = cal["locks"]["ordinary"]["cal_recall80"]
    assert cut == audit.ORIG_CUT
    data_by_day, sites, distances, provenance = prepare(data)
    repeat = (json.dumps(overview(data_by_day, sites, distances, provenance),
                         indent=2, allow_nan=False) + "\n").encode()
    assert repeat == expected.replace(b"\r\n", b"\n")

    truth = {day: audit.references(project, data, day, raw["origin"])
             for day, raw in data_by_day.items()}
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    outputs = {}
    for scope, (area, ships) in SCOPES.items():
        banks, all_calls, modes = {}, {}, {}
        for day, raw in data_by_day.items():
            origin = raw["origin"]
            calls = raw["calls"][scope]
            banks[day] = scene_for(calls, truth[day][scope], origin)
            calls = calls[calls[:, 0] >= cut]
            all_calls[day] = calls
            current_supported, common, nearest = queries(calls, origin, raw[scope], sites)
            rc = calls[:, 1:3].astype(int)
            for direction, shift in SHIFTS_RC.items():
                moved = rc + shift
                coords = audit.points(np.column_stack((calls[:, 0], moved)), origin)
                if len(sites):
                    direct = cdist(coords, sites).min(axis=1)
                    np.testing.assert_allclose(direct, nearest[direction], atol=1e-9, rtol=0)
            modes[day] = {
                radius: dict(
                    all_current=current_supported & (nearest["current"] <= radius),
                    **{f"common_{direction}": common & (values <= radius)
                       for direction, values in nearest.items()},
                ) for radius in DISTANCE_M
            }
        assert sum(len(scene.ship_ids) for scene in banks.values()) == ships
        baseline_records = {day: banks[day].mark(calls) for day, calls in all_calls.items()}
        baseline, base_selected = snapshot(baseline_records, banks, cut)
        assert (baseline["tp"], baseline["fp"]) == {
            "full": (136, 631), "sub": (27, 59),
        }[scope]
        for day, calls in all_calls.items():
            checks(mark_scene, banks[day], calls, baseline["days"][day]["role_counts"], cut)

        result = {"area_km2": area, "ship_references": ships, "baseline": baseline, "gates": {}}
        for radius in DISTANCE_M:
            result["gates"][radius] = {}
            for mode in modes[audit.DAYS[0]][radius]:
                retained, records, removed = {}, {}, {}
                for day, calls in all_calls.items():
                    mask = modes[day][radius][mode]
                    retained[day] = calls[~mask]
                    records[day] = banks[day].mark(retained[day])
                    removed_ids = {banks[day].order[tuple(row[1:])] for row in calls[mask]}
                    removed[day] = dict(Counter(role for _, role, _, idx in baseline_records[day]
                                                if idx in removed_ids))
                    label_free = original_coverage["scenes"][day][scope]["populations"]["fixed_high"]
                    if mode == "all_current":
                        expected_removed = label_free["current_query_hits"][str(radius)]
                    else:
                        expected_removed = label_free["common_support_hits"][str(radius)][mode[7:]]
                    assert mask.sum() == expected_removed == sum(removed[day].values())
                filtered, new_selected = snapshot(records, banks, cut)
                for day, calls in retained.items():
                    checks(mark_scene, banks[day], calls, filtered["days"][day]["role_counts"], cut)
                roles = Counter()
                for partial in removed.values():
                    roles.update(partial)
                result["gates"][radius][mode] = dict(
                    point=filtered, baseline_rows_suppressed=dict(roles),
                    baseline_rows_suppressed_by_day=removed,
                    identity_turnover=turnover(base_selected, new_selected, banks),
                )
        outputs[scope] = result
    return {
        "protocol_sha256": sha256(protocol).hexdigest(),
        "label_free_coverage_sha256": sha256(expected).hexdigest(),
        "frozen_july_cut": cut,
        "distance_checked_by_dense_direct_distances": True,
        "all_score_role_counts_checked_with_original_scorer": True,
        "formal_confirmation_scored": False,
        "scopes": outputs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "replay.json")
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.data, args.project), indent=2, allow_nan=False)
                           + "\n", encoding="utf-8")
