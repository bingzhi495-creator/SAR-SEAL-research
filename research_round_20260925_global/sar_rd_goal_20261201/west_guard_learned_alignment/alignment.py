"""Freeze aligned, ablated and displaced guard ranking on July development areas."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import isclose
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
BASE = PUBLIC / "west_guard_monotone_prototypes"
sys.path[:0] = [str(BASE), str(PUBLIC / "west_joint_guard_capacity_placebo")]

from capacity import SEEDS, permute_triplets, score_strata
from prototypes import group_rows, nonnegative, prepare_training, read

ALIGNED = "nonnegative_linear"
CONTROL = ("no_triplet", *(f"shifted_{seed}" for seed in SEEDS))
ARMS = ("original", ALIGNED, *CONTROL, "shifted_inference_only")


def fit_heads(r, project, data):
    core, measurements, known_rows, known_labels, facts = prepare_training(r, project, data)
    raw = np.vstack([value for _, value in measurements])
    dates = np.concatenate([np.repeat(day, len(value)) for day, value in measurements])
    group_summary, aligned_steps = core.finish(raw, known_rows, known_labels)
    active_known = np.isin(group_rows(raw[known_rows], core.threshold), list(core.suppliers))
    known = known_rows[active_known]
    labels = known_labels[active_known]
    groups = score_strata(raw, dates, core.threshold)
    stripped = ((raw[known] - core.center) / core.spread).copy()
    stripped[:, -3:] = 0.0
    weights, steps = nonnegative(stripped, labels)
    iterations = {"no_triplet": steps}
    models = {"no_triplet": weights}
    moved = {}
    for seed in SEEDS:
        shifted, receipt = permute_triplets(raw, groups, seed)
        feat = (shifted[known] - core.center) / core.spread
        model, steps = nonnegative(feat, labels)
        name = f"shifted_{seed}"
        models[name], iterations[name] = model, steps
        moved[name] = receipt
    history = read(BASE / "lock.json")["training"]
    original = dict(fit_dates=facts, groups=group_summary, linear_solver_steps=aligned_steps,
                    parameters_linear=len(core.weights), conditional_and_guard_heads_reproduced=True,
                    late_refs_used=False)
    if original != history:
        raise ValueError("Historical aligned 6-axis training receipt changed")
    return (core, models), dict(
        aligned_receipt=original, iterations=iterations, distinct_labeled_fit=[
            int(labels.sum()), int((~labels).sum())], fit_permutations=moved,
        aligned_training_reproduced=True, late_refs_used=False,
    )


def decision(weights, values):
    clean = np.nan_to_num(values, nan=0.0)
    return weights[0] + clean @ weights[1:]


def baseline_difference(previous, current, field=""):
    """Allow rounding on score thresholds while requiring exact counts and rule choices."""
    if isinstance(previous, dict) and isinstance(current, dict) and previous.keys() == current.keys():
        return max((baseline_difference(value, current[key], key) for key, value in previous.items()), default=0.0)
    if isinstance(previous, list) and isinstance(current, list) and len(previous) == len(current):
        return max((baseline_difference(x, y, field) for x, y in zip(previous, current, strict=True)), default=0.0)
    if previous == current:
        return 0.0
    if field == "threshold" and isinstance(previous, float) and isinstance(current, float):
        if isclose(previous, current, rel_tol=0.0, abs_tol=1e-12):
            return abs(previous - current)
    raise ValueError(f"Historical baseline field differs outside score rounding: {field!r}")


def frame(r, cfar, project, data, day, model, receipts):
    core, weights = model
    matrix = core.condition["load_matrix"](r.engine, data, project, day, "full")
    values = core.measurements(r, project, data, day, matrix)
    aligned = core.predict(values)[:, 0]
    ready = np.isfinite(aligned)
    output = np.full((len(values), len(ARMS) - 1), np.nan)
    output[:, 0] = aligned
    normalized = (values[ready] - core.center) / core.spread
    normalized[:, -3:] = 0.0
    output[ready, 1] = decision(weights["no_triplet"], normalized)

    groups = score_strata(values, np.repeat(day, len(values)), core.threshold)
    inference_trials = []
    moved = {}
    for index, seed in enumerate(SEEDS, start=2):
        shifted, receipt = permute_triplets(values, groups, seed)
        x = (shifted[ready] - core.center) / core.spread
        name = f"shifted_{seed}"
        output[ready, index] = decision(weights[name], x)
        inference_trials.append(decision(core.weights, x))
        moved[name] = receipt
    output[ready, -1] = np.mean(inference_trials, axis=0)
    if not np.array_equal(np.isfinite(output), np.broadcast_to(ready[:, None], output.shape)):
        raise ValueError("The ranking arms differ in usable candidate coverage")

    graph, _, _ = cfar.attach(r, data, project, day, "full", (matrix.calls, matrix.calls, None),
                              day in core.condition["EARLY"])
    receipts[day] = dict(candidates=len(values), common_support=int(ready.sum()), permuted=moved)
    print(day, len(values), int(ready.sum()), flush=True)
    return graph, matrix.calls, output


def run(project, data, destination):
    spec = spec_from_file_location("_guard_alignment_replay", PUBLIC / "west_rd_path_prominence/path_prominence.py")
    replay = module_from_spec(spec)
    spec.loader.exec_module(replay)
    receipts = {}
    replay.ARMS = replay.scene.ARMS = ARMS
    replay.HERE = HERE
    replay.fit = fit_heads
    replay.frames = lambda r, cfar, project, data, day, models: frame(
        r, cfar, project, data, day, models, receipts)
    replay.run(project, data, destination)

    threshold_difference = {}
    for name in ("lock.json", "results.json"):
        previous = read(BASE / name)
        current = read(destination / name)
        threshold_difference[name] = {
            arm: baseline_difference(previous["arms"][arm], current["arms"][arm])
            for arm in ("original", ALIGNED)
        }
    payload = dict(arm_support=receipts, original_and_aligned_decision_counts_exact=True,
                   historical_maximum_absolute_threshold_difference=threshold_difference,
                   formal_confirmation_scored=False)
    (destination / "support.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    names = ("lock.json", "results.json", "support.json")
    if args.verify:
        with TemporaryDirectory(prefix="rd_guard_align_", dir=args.data) as temp:
            destination = Path(temp)
            run(args.project, args.data, destination)
            hashes = {}
            for name in names:
                payload = (destination / name).read_bytes()
                if payload != (HERE / name).read_bytes():
                    raise ValueError(f"Independent replay differs in {name}")
                hashes[name] = sha256(payload).hexdigest()
        (HERE / "verification.json").write_text(json.dumps(dict(byte_exact=hashes), indent=2) + "\n",
                                                encoding="utf8")
    else:
        if any((HERE / name).exists() for name in names):
            raise FileExistsError("Existing alignment receipt")
        with TemporaryDirectory(prefix="rd_guard_align_initial_", dir=args.data) as temp:
            destination = Path(temp)
            run(args.project, args.data, destination)
            for name in names:
                (destination / name).replace(HERE / name)


if __name__ == "__main__":
    main()
