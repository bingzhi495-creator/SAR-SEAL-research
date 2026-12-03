"""Test the incremental shared-budget capacity of July-signed short guard IQ."""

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
GUARD = PUBLIC / "west_short_vh_guard_iq_prediction"
PREVIOUS = PUBLIC / "west_score_conditional_budget_closure"
PRIOR_OUTPUT = PREVIOUS / "results.json"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(project, data):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    previous = runpy.run_path(str(PREVIOUS / "condition_closure.py"))
    c_path, m_path = previous["CLOSURE"], previous["CONDITION"]
    sys.path.insert(0, str(c_path))
    closure = runpy.run_path(str(c_path / "replay.py"))
    condition = runpy.run_path(str(m_path / "condition.py"))
    guard = runpy.run_path(str(GUARD / "guard_iq.py"))
    r, cfar, short = closure["registered_code"](project)
    cnn, cnn_fit = short.fit(r, project, data)
    cond, _, pooled, _, cond_fit = condition["fit"](r.engine, project, data)
    physical, guard_fit = guard["fit"](r, project, data)
    lock_paths = {"cnn": previous["SHORT_LOCK"], "conditional": previous["COND_LOCK"],
                  "guard": GUARD / "lock.json"}
    assert cnn_fit == read(lock_paths["cnn"])["fit"]
    assert cond_fit == read(lock_paths["conditional"])["training"]
    assert guard_fit == read(lock_paths["guard"])["training"]
    sign = np.sign([head.coef_[0, 1] for _, head in physical])
    names = guard["ARMS"][1:]
    print("Verified July fit receipts and signed feature directions", sign.tolist(), flush=True)

    late = {day: short.make_frames(r, cfar, project, data, day, ("full",), cnn)["full"]
            for day in condition["LATE"]}
    existing, roles, days, edges = closure["detect_roles"](
        r, late, "full", cfar, data, only_high=False, include_legacy=True)
    summary = {}
    arrays = []
    for day, (_, calls, _) in late.items():
        matrix = condition["load_matrix"](r.engine, data, project, day, "full")
        np.testing.assert_array_equal(matrix.calls, calls)
        treatment = condition["designs"](matrix, condition["describe"](matrix), pooled)
        transformed = np.full((len(calls), len(previous["NEW_AXES"])), np.nan)
        for i, arm in enumerate(previous["NEW_AXES"]):
            transformed[matrix.valid, i] = cond[arm].decision_function(treatment[arm][matrix.valid])
        raw_guard = guard["measure"](r, project, data, day, calls)
        mapped = raw_guard * sign
        supported = np.isfinite(mapped).all(axis=1)
        assert np.array_equal(np.isfinite(mapped), np.broadcast_to(supported[:, None], mapped.shape))
        empty = np.where(supported, 0.0, np.nan)
        arrays.append(np.column_stack((transformed, empty, mapped)))
        high = calls[:, 0] >= r.CUT
        summary[day] = {"full_guard_support": int(supported.sum()),
                        "original_high_guard_support": int((supported & high).sum())}

    scores = np.column_stack((existing, np.vstack(arrays)))
    base = tuple(range(existing.shape[1] + len(previous["NEW_AXES"])))
    support, magnitude, shifted, sync = range(len(base), scores.shape[1])
    families = {
        "registered_condition_pair": (base, True),
        "new_support_only": (base + (support,), True),
        "with_magnitude_only": (base + (magnitude,), True),
        "with_shifted_guard": (base + (shifted,), True),
        "with_synchronous_guard": (base + (sync,), True),
    }
    summarize = previous["summarize"]
    joint = summarize(closure, scores, roles, days, edges, families, r.CUT)
    at_high = scores[:, 0] >= r.CUT
    high = summarize(closure, scores[at_high], roles[at_high], np.asarray(days)[at_high].tolist(),
                     edges[at_high], families, None)
    expected = read(PRIOR_OUTPUT)
    for name, item in (("all_pool", joint), ("original_high_pool", high)):
        assert item["matched"]["registered_condition_pair"] == expected[name]["matched"]["with_both"]
        assert item["geometry_only_max_match"] == expected[name]["geometry_only_max_match"]
        for metric in previous["CHARGES"]:
            baseline = np.asarray(item["matched"]["new_support_only"][metric])
            for label in ("with_magnitude_only", "with_shifted_guard", "with_synchronous_guard"):
                assert (np.asarray(item["matched"][label][metric]) >= baseline).all()
    return {
        "protocol_sha256": digest(HERE / "PROTOCOL_ZH.md"),
        "registered_lock_sha256": {name: digest(path) for name, path in lock_paths.items()},
        "reference_previous_bound_sha256": digest(PRIOR_OUTPUT),
        "three_july_receipts_equal": True, "formal_confirmation_scored": False,
        "july_on_raw_score_guard_arms_removed": True,
        "july_learned_feature_sign": {name: int(value) for name, value in zip(names, sign, strict=True)},
        "support_by_day": summary, "all_pool": joint, "original_high_pool": high,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    output = json.dumps(run(args.project, args.data), indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"
    result = HERE / "results.json"
    if args.verify:
        assert result.read_bytes() == output
        receipt = {"byte_exact_results_sha256": digest(result)}
        (HERE / "verification.json").write_bytes((json.dumps(receipt, indent=2) + "\n").encode("utf-8"))
    else:
        with result.open("xb") as stream:
            stream.write(output)
