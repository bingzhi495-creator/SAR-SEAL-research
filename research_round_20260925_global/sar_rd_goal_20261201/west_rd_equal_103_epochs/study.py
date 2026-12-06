"""Replay the existing native RD ranking head at the published ESA stop length."""
import argparse
from functools import cache
from hashlib import sha256
from math import ceil
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

HERE = Path(__file__).resolve().parent
LENGTH_PROFILE = HERE.parent / "west_rd_training_length_profile"
sys.path.insert(0, str(LENGTH_PROFILE))
from length import read, recalibrate, save, train_cutoff

EPOCHS = 103
FIT_OBJECTS = 167
COMPARE = (100, 300, 500)
OUTPUTS = ("lock.json", "results.json")


def expected_budget():
    steps = ceil(EPOCHS * FIT_OBJECTS / train_cutoff.BATCH)
    slots = steps * train_cutoff.BATCH
    return dict(updates=steps, sample_slots=slots, equivalent_exposures=slots / FIT_OBJECTS,
                parameters=337, final_lr=train_cutoff.LR * .01)


def validate_training(training):
    for metric, expected in expected_budget().items():
        if training[metric] != expected:
            raise ValueError(f"Realized budget differs for {metric}: {training[metric]} != {expected}")


def collect(r, cfar, early, late, cut, support, training, output):
    validate_training(training["details"])
    if sum(sum(counts.values()) for counts in training["per_day"].values()) != FIT_OBJECTS:
        raise ValueError("The number of distinct fitting objects changed.")
    cached_late = cache(late)
    recalibrate.study(r, cfar, early, cached_late, cut, support, training, output,
                      methods=train_cutoff.ARMS, widths=train_cutoff.WIDTHS,
                      protocol=HERE / "PROTOCOL_ZH.md")

    report_file = output / "results.json"
    report = read(report_file)
    area, ships = r.engine.SCOPES["full"]
    snapshot = r.engine.earlier_score.snapshot
    common_half = {}
    for method in train_cutoff.ARMS:
        ranking, _ = recalibrate.confirm.ranked(r, cached_late(), "stacked", method, .5, cut)
        target = cfar.prefix_metrics(ranking, ceil(.8 * ships))[1]
        common_half[method] = dict(at_inherited_threshold=snapshot(ranking, cut, ships, area),
                                   retrospective_same_recall=snapshot(ranking, target, ships, area))
    report["common_half"] = common_half

    old_locks = read(LENGTH_PROFILE / "lock.json")["budgets"]
    old_results = read(LENGTH_PROFILE / "results.json")["budgets"]
    comparison = {}
    for rounds in COMPARE:
        lock, evaluation = old_locks[str(rounds)], old_results[str(rounds)]
        if evaluation["previous_point"] != report["previous_point"]:
            raise ValueError(f"The historical common point changed at {rounds} rounds.")
        comparison[str(rounds)] = dict(
            updates=lock["training"]["details"]["updates"],
            sample_slots=lock["training"]["details"]["sample_slots"],
            binary_recall=evaluation["report"]["binary"]["recall"]["frozen"],
            binary_fixed_half=evaluation["common_half"]["binary"],
        )
    report["historical_comparison"] = comparison
    report["training_reference"] = dict(
        external_max_epochs=300, external_logged_epochs=EPOCHS, external_best_fitness_epoch=73,
        external_optimizer_updates_verified=False, match_dimension="training_exposure_rounds",
    )
    save(report_file, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify and any((HERE / name).exists() for name in OUTPUTS):
        raise FileExistsError("Existing 103-equivalent-round results")

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with TemporaryDirectory(prefix="west_rd_equal_103_", dir=args.data) as scratch:
        work = Path(scratch)
        train_cutoff.run(args.project, args.data, work, followup=collect, exposure_rounds=EPOCHS)
        if args.verify:
            digests = {}
            for name in OUTPUTS:
                payload = (work / name).read_bytes()
                if payload != (HERE / name).read_bytes():
                    raise ValueError(f"Independent CPU repeat differs in {name}.")
                digests[name] = sha256(payload).hexdigest()
            save(HERE / "verification.json", dict(byte_exact=digests, formal_confirmation_scored=False))
        else:
            for name in OUTPUTS:
                (work / name).replace(HERE / name)


if __name__ == "__main__":
    main()
