"""Extend the West shared-budget bound with July-trained score-conditional axes."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
CLOSURE = PUBLIC / "west_budget_score_closure"
CONDITION = PUBLIC / "west_score_conditional_normalization"
SHORT_LOCK = PUBLIC / "west_short_cnn_scene/lock.json"
COND_LOCK = CONDITION / "lock.json"
BUDGET = 3
CHARGES = ("confirmed_nonships_only", "confirmed_plus_unmatched")
NEW_AXES = ("scene_conditional", "pooled_conditional")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def summarize(closure, table, roles, dates, edges, family, gate):
    evidence = closure["evaluate"](table, roles, dates, edges, BUDGET, family, high_gate=gate)
    return {
        "geometry_only_max_match": evidence["geometry_only_max_match"],
        "roles_before_maximum_matching": evidence["role_counts_before_matching"],
        "axis_available": int(np.isfinite(table[:, -1]).sum()),
        "matched": {
            name: {key: info[key]["matched_by_shared_budget"] for key in CHARGES}
            for name, info in evidence["families"].items()
        },
        "per_candidate_budget_comparison": {
            name: {key: info[key]["matched_by_per_candidate_budget"] for key in CHARGES}
            for name, info in evidence["families"].items()
        },
    }


def run(project, data):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path.insert(0, str(CLOSURE))
    old = runpy.run_path(str(CLOSURE / "replay.py"))
    condition = runpy.run_path(str(CONDITION / "condition.py"))
    r, cfar, short = old["registered_code"](project)
    cnn, cnn_fit = short.fit(r, project, data)
    short_lock = json.loads(SHORT_LOCK.read_bytes())
    assert cnn_fit == short_lock["fit"]
    model, _, pooled, _, condition_fit = condition["fit"](r.engine, project, data)
    normalizer_lock = json.loads(COND_LOCK.read_bytes())
    assert condition_fit == normalizer_lock["training"]
    print("July fit receipts verified for both registered models", flush=True)

    dates = condition["LATE"]
    late = {day: short.make_frames(r, cfar, project, data, day, ("full",), cnn)["full"] for day in dates}
    existing, roles, days, edges = old["detect_roles"](
        r, late, "full", cfar, data, only_high=False, include_legacy=True)
    additions = []
    for day in dates:
        matrix = condition["load_matrix"](r.engine, data, project, day, "full")
        np.testing.assert_array_equal(matrix.calls, late[day][1])
        design = condition["designs"](matrix, condition["describe"](matrix), pooled)
        rows = np.full((len(matrix.calls), len(NEW_AXES) + 1), np.nan)
        rows[matrix.valid, 0] = 0
        for j, arm in enumerate(NEW_AXES, start=1):
            rows[matrix.valid, j] = model[arm].decision_function(design[arm][matrix.valid])
        assert np.array_equal(np.isfinite(rows[:, 1]), np.isfinite(rows[:, 0]))
        assert np.array_equal(np.isfinite(rows[:, 2]), np.isfinite(rows[:, 0]))
        additions.append(rows)

    scores = np.column_stack((existing, np.vstack(additions)))
    original = tuple(range(existing.shape[1]))
    support, scene, pooled_index = range(existing.shape[1], scores.shape[1])
    family = {
        "registered": (original, True),
        "extra_support_only": (original + (support,), True),
        "with_scene_conditional": (original + (scene,), True),
        "with_pooled_conditional": (original + (pooled_index,), True),
        "with_both": (original + (scene, pooled_index), True),
    }
    full = summarize(old, scores, roles, days, edges, family, r.CUT)
    baseline = full["matched"]["registered"]
    assert [baseline[case][BUDGET] for case in CHARGES] == [115, 94]
    high = scores[:, 0] >= r.CUT
    restricted = summarize(old, scores[high], roles[high], np.asarray(days)[high].tolist(),
                           edges[high], family, None)
    assert (full["geometry_only_max_match"], restricted["geometry_only_max_match"]) == (153, 136)
    for scope in (full, restricted):
        for charge in CHARGES:
            curves = scope["matched"]
            for axis_name in ("with_scene_conditional", "with_pooled_conditional", "with_both"):
                assert np.all(np.asarray(curves[axis_name][charge]) >= curves["extra_support_only"][charge])
    area, n = r.engine.SCOPES["full"]
    return {
        "protocol_sha256": digest(HERE / "PROTOCOL_ZH.md"),
        "registered_lock_sha256": {"short_CNN": digest(SHORT_LOCK), "conditional": digest(COND_LOCK)},
        "both_early_fits_reproduced": True,
        "late_references_read_before_fit_checks": False,
        "budget": BUDGET, "area_km2": area, "reference_observations": n,
        "all_pool": full, "original_high_pool": restricted,
        "candidate_scores_or_weights_saved": False, "formal_confirmation_scored": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    result = json.dumps(run(args.project, args.data), indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"
    path = HERE / "results.json"
    if args.verify:
        assert result == path.read_bytes()
        (HERE / "verification.json").write_bytes(
            (json.dumps({"byte_exact_results_sha256": digest(path)}, indent=2) + "\n").encode("utf-8"))
    else:
        with path.open("xb") as handle:
            handle.write(result)
