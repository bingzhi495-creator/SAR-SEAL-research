"""Run the 103-round control with the existing deterministic range-order trainer."""

import argparse
from hashlib import sha256
from math import ceil
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "native_rd_range_order_control"
sys.path.insert(0, str(PRIOR))
import study


ROUNDS = 103
FILES = ("lock.json", "results.json")
CONFIGURE_TORCH = study.length.configure_torch
PRIOR_BUDGET = study.training_budget


def training_budget(rows, rounds):
    if rounds != ROUNDS:
        return PRIOR_BUDGET(rows, rounds)
    batch = study.length.BATCH
    updates = ceil(rounds * rows / batch)
    if updates < study.length.STEPS:
        raise ValueError("A fold must retain the original teacher's full training prefix")
    return dict(fit_count=rows, updates_per_seed_per_arm=updates,
                slots_per_seed_per_arm=updates * batch)


def configure_worker():
    """Register the budget in both the main process and fresh fold workers."""
    CONFIGURE_TORCH()
    study.training_budget = training_budget


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def provenance():
    full = training_budget(137, ROUNDS)
    return dict(student_equal_rounds=ROUNDS, student_fit_budget=full,
                full_fit_cosine_t_max=full["updates_per_seed_per_arm"] - 1,
                student_optimizer="AdamW", student_initial_lr=.002, student_final_lr=.00002,
                student_weight_decay=.01, feature_weight=study.previous.FEATURE_WEIGHT,
                teacher_updates=study.length.STEPS, shared_batch_prefix_from_300=True,
                prior_300_sha256={name: digest(PRIOR / name) for name in FILES},
                order_trainer_sha256=digest(PRIOR / "study.py"),
                feature_trainer_sha256=digest(study.previous.HERE / "feature.py"),
                ordinary_cohort_receipt_sha256=digest(study.length.PARENT / "materialization.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=(1, 2, 3, 4))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any((HERE / name).exists() != args.verify for name in FILES):
        raise ValueError("Check whether the original receipts already exist")
    configure_worker()
    study.length.configure_torch = configure_worker
    with TemporaryDirectory(prefix="rd_range_order_103_", dir=args.data) as scratch:
        work = Path(scratch)
        cohort = work / "cohort.npz"
        materialization_start = perf_counter()
        study.length.materialize_scratch(args.project, args.data, cohort)
        started = perf_counter()
        study.run(cohort, work, args.workers, rounds=ROUNDS, protocol=HERE / "PROTOCOL_ZH.md",
                  provenance=provenance())
        elapsed = round(perf_counter() - started, 3)
        timing = dict(fit_calibration_and_scoring_seconds=elapsed,
                      cohort_materialization_seconds=round(started - materialization_start, 3),
                      cohort_materialization_excluded=True, workers=args.workers, device="local CPU")
        if args.verify:
            if any((HERE / name).read_bytes() != (work / name).read_bytes() for name in FILES):
                raise ValueError("Independent 103-round replay changed an aggregate")
            study.length.write_json(HERE / "verification.json", dict(
                byte_exact={name: digest(work / name) for name in FILES},
                runtime=timing, formal_confirmation_scored=False))
        else:
            for name in FILES:
                (work / name).replace(HERE / name)
            study.length.write_json(HERE / "runtime.json", timing)
    print(f"Completed 103-round fitting, calibration and scoring after {elapsed} s.", flush=True)


if __name__ == "__main__":
    main()
