"""Reproduce the robust range-mode head and run its matched input controls."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "west_rd_scene_percentile_transfer"
NAMES = ("scene_percentile_lock.json", "results.json", "existing_arm_check.json")
HEADS = {
    "robust_range": ("actual_range_mode", "robust", False),
    "robust_hann": ("common_hann", "robust", False),
    "robust_phase": ("second_half_phase_control", "robust", False),
    "robust_swap": ("matched_score_swap", "robust", False),
    "robust_support": ("short_support_only", "robust", False),
}


def supply_support_control(frame):
    actual = frame.features["actual_range_mode"]
    support = np.isfinite(actual[:, 4])
    if not np.array_equal(support, np.isfinite(actual[:, 5])):
        raise ValueError("Expected common short-window support in both readouts")
    control = actual.copy()
    control[support, 4] = 0.
    control[support, 5] = actual[support, 1]
    frame.features["short_support_only"] = control
    frame.groups["short_support_only"] = frame.groups["actual_range_mode"].copy()


def read(path):
    return json.loads(path.read_bytes())


def check_reference(output):
    early, baseline_early = (read(path / NAMES[0]) for path in (output, SOURCE))
    late, baseline_late = (read(path / NAMES[1]) for path in (output, SOURCE))
    for arm in ("inherited", "robust_range"):
        if early["decisions"][arm] != baseline_early["decisions"][arm]:
            raise ValueError(f"Published early decision changed for {arm}")
        if late["results"][arm] != baseline_late["results"][arm]:
            raise ValueError(f"Published late result changed for {arm}")
    for day, receipt in early["fitted"].items():
        baseline = baseline_early["fitted"][day]
        for key in ("known_positive", "explicit_nonship", "updates", "steps_times_batch",
                    "equivalent_epochs", "seeds", "batch"):
            if receipt[key] != baseline[key]:
                raise ValueError(f"Source fold changed in {key}")
        key = "actual_range_mode_robust"
        if receipt["branches"][key] != baseline["branches"][key]:
            raise ValueError("True range model did not exactly match the previous fit")
    return dict(checked_arms=["inherited", "robust_range"], checks=["fit", "early decision", "late aggregate"],
                published_sha256={name: sha256((SOURCE / name).read_bytes()).hexdigest() for name in NAMES[:2]},
                formal_confirmation_scored=False)


def run(project, data, working, *, common_threshold=False):
    prior_cuts = read(SOURCE / NAMES[0])["decisions"]["inherited"]["cuts"] if common_threshold else None
    common_points = {}
    spec = spec_from_file_location("published_percentile_fit", SOURCE / "study.py")
    source = module_from_spec(spec)
    with patch.object(sys, "path", [str(SOURCE), *sys.path]):
        spec.loader.exec_module(source)

    def fit(frame):
        supply_support_control(frame)
        return fit_original(frame)

    def predict(previous, engine, frames, fits, *, early):
        for frame in frames.values():
            supply_support_control(frame)
        ranked = predict_original(previous, engine, frames, fits, early=early)
        if prior_cuts is not None and not early:
            area, reference = engine.SCOPES["full"]
            common_points.update({arm: previous.snapshot_points(engine.earlier_score, rows, reference, area, prior_cuts)
                                  for arm, rows in ranked.items()})
        return ranked

    fit_original, predict_original = source.fit_fold, source.predictions
    with patch.multiple(source, HEADS=HEADS, HERE=HERE, fit_fold=fit, predictions=predict):
        source.run(project, data, working)
    save(working / NAMES[2], check_reference(working))
    if prior_cuts is not None:
        if set(common_points) != {"inherited", *HEADS}:
            raise ValueError("Expected all branches in the fixed-threshold diagnostic")
        save(working / "common_thresholds.json", dict(
            cuts_from_previous_inherited=prior_cuts, outcomes=common_points, formal_confirmation_scored=False,
            supplemental_protocol_sha256=sha256((HERE / "COMMON_THRESHOLD_ZH.md").read_bytes()).hexdigest()))


def save(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--common-threshold", action="store_true")
    args = parser.parse_args()
    if args.common_threshold and not args.verify:
        parser.error("--common-threshold extends only a replay of the original experiment")
    if any((HERE / name).exists() != args.verify for name in NAMES):
        raise ValueError("Use --verify after the first recorded experimental execution")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with TemporaryDirectory(prefix="west_robust_scale_", dir=args.data) as temp:
        working = Path(temp)
        run(args.project, args.data, working, common_threshold=args.common_threshold)
        digests = {}
        for name in NAMES:
            payload = (working / name).read_bytes()
            if args.verify:
                if payload != (HERE / name).read_bytes():
                    raise ValueError(f"Independent execution differs in {name}")
                digests[name] = sha256(payload).hexdigest()
            else:
                with (HERE / name).open("xb") as file:
                    file.write(payload)
        if args.common_threshold:
            name = "common_thresholds.json"
            payload = (working / name).read_bytes()
            if (HERE / name).exists():
                if (HERE / name).read_bytes() != payload:
                    raise ValueError("Independent replay differs in the fixed-threshold diagnostic")
                digests[name] = sha256(payload).hexdigest()
            else:
                with (HERE / name).open("xb") as output:
                    output.write(payload)
        if args.verify:
            save(HERE / "verification.json", dict(byte_exact=digests, formal_confirmation_scored=False))


if __name__ == "__main__":
    main()
