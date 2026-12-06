"""Run or independently verify the 500-round native RD range-order comparison."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent / "native_rd_range_order_control"
sys.path.insert(0, str(SHORT))
import study

ROUNDS = 500
FILES = ("lock.json", "results.json")


def provenance():
    short_receipts = {name: sha256((SHORT / name).read_bytes()).hexdigest() for name in FILES}
    trainer = study.previous.HERE / "feature.py"
    cohort = study.length.PARENT / "materialization.json"
    fit_budget = study.training_budget(137, ROUNDS)
    return dict(student_equal_rounds=ROUNDS, student_fit_budget=fit_budget,
                full_fit_cosine_t_max=fit_budget["updates_per_seed_per_arm"] - 1,
                student_initial_lr=.002, student_final_lr=.00002,
                student_optimizer="AdamW", student_weight_decay=.01, feature_weight=study.previous.FEATURE_WEIGHT,
                teacher_updates=study.length.STEPS, shared_batch_prefix_from_300=True,
                same_budget_500_aligned_anchor="new feature result", previous_300_receipts_sha256=short_receipts,
                feature_trainer_sha256=sha256(trainer.read_bytes()).hexdigest(),
                ordinary_cohort_receipt_sha256=sha256(cohort.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=(1, 2, 3, 4))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    output = args.output.resolve()
    if output == SHORT:
        raise ValueError("Keep the 500-round outputs outside the original 300-round directory")
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() != args.verify for name in FILES):
        raise ValueError("Check whether the 500-round receipts already exist")
    study.length.configure_torch()
    with TemporaryDirectory(prefix="rd_range_order_500_", dir=args.data) as scratch:
        work = Path(scratch)
        cohort = work / "cohort.npz"
        materialization_start = perf_counter()
        study.length.materialize_scratch(args.project, args.data, cohort)
        started = perf_counter()
        study.run(cohort, work, args.workers, rounds=ROUNDS, protocol=HERE / "STUDY_ZH.md",
                  provenance=provenance())
        elapsed = round(perf_counter() - started, 3)
        if args.verify:
            if any((output / name).read_bytes() != (work / name).read_bytes() for name in FILES):
                raise ValueError("Independent 500-round replay changed an aggregate")
            study.length.write_json(output / "verification.json", dict(
                byte_exact={name: sha256((work / name).read_bytes()).hexdigest() for name in FILES},
                formal_confirmation_scored=False))
        else:
            for name in FILES:
                (work / name).replace(output / name)
            study.length.write_json(output / "runtime.json", dict(
                fit_calibration_and_scoring_seconds=elapsed, workers=args.workers, device="local CPU",
                cohort_materialization_seconds=round(started-materialization_start, 3),
                cohort_materialization_excluded=True))
    print(f"Completed 500-round training, calibration and scoring after {elapsed} s.", flush=True)


if __name__ == "__main__":
    main()
