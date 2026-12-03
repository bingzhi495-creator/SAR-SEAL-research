"""Compare full training schedules for the same range-Doppler confirmation head."""
import argparse
from functools import cache, partial
from hashlib import sha256
import json
from math import ceil
from multiprocessing import get_context
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
for folder in ("west_rd_cutoff_training_300", "west_rd_nonship_recalibration"):
    sys.path.insert(0, str(PUBLIC / folder))
import recalibrate
import train_cutoff

BUDGETS = (100, 200, 300, 500)
FILE_NAMES = ("lock.json", "results.json")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, record):
    path.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8", newline="\n")


def run_budget(project, data, output, rounds):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    calibration = partial(recalibrate.study, methods=train_cutoff.ARMS, widths=train_cutoff.WIDTHS,
                          protocol=HERE / "PROTOCOL_ZH.md")

    def collect(r, cfar, early, late, cut, support, training, destination):
        cached_late = cache(late)
        calibration(r, cfar, early, cached_late, cut, support, training, destination)

        snapshot = r.engine.earlier_score.snapshot
        area, ships = r.engine.SCOPES["full"]
        common = {}
        for method in train_cutoff.ARMS:
            ranking, _ = recalibrate.confirm.ranked(r, cached_late(), "stacked", method, .5, cut)
            target = cfar.prefix_metrics(ranking, ceil(.8 * ships))[1]
            common[method] = {
                "at_inherited_threshold": snapshot(ranking, cut, ships, area),
                "retrospective_same_recall": snapshot(ranking, target, ships, area),
            }
        save(destination / "common_half.json", common)

    train_cutoff.run(project, data, output, followup=collect, exposure_rounds=rounds)


def run(project, data, work):
    locks = {}
    results = {}
    context = get_context("spawn")

    for rounds in BUDGETS:
        current = work / str(rounds)
        current.mkdir()
        print(f"Training {rounds} equivalent rounds.", flush=True)
        # The inherited evaluators import modules with overlapping names.
        # Give each run a clean interpreter, just as in the standalone CLI.
        worker = context.Process(target=run_budget, args=(project, data, current, rounds))
        worker.start()
        worker.join()
        if worker.exitcode != 0:
            raise RuntimeError(f"The {rounds}-round experiment exited with code {worker.exitcode}.")
        locks[rounds] = read(current / "lock.json")
        results[rounds] = read(current / "results.json")
        results[rounds]["common_half"] = read(current / "common_half.json")

    old = PUBLIC / "west_rd_cutoff_training_recal"
    for name, previous in read(old / "lock.json").items():
        if name != "protocol_sha256" and locks[300][name] != previous:
            raise ValueError(f"The 300-round previous July lock differs in {name}.")
    for name, previous in read(old / "results.json").items():
        if name != "lock_sha256" and results[300][name] != previous:
            raise ValueError(f"The 300-round previous historical result differs in {name}.")
    old_common = read(PUBLIC / "west_rd_cutoff_training_300" / "results.json")["methods"]
    for method, current in results[300]["common_half"].items():
        if (current["at_inherited_threshold"] != old_common[method]["common_half"]["frozen"]
                or current["retrospective_same_recall"] != old_common[method]["common_half"]["same132"]):
            raise ValueError(f"The 300-round fixed-width diagnostic differs for {method}.")

    save(work / "lock.json", {"budgets": locks, "formal_confirmation_scored": False})
    save(work / "results.json", {"budgets": results, "formal_confirmation_scored": False,
                                "previous_300_reproduced": True,
                                "lock_sha256": sha256((work / "lock.json").read_bytes()).hexdigest()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify and any((HERE / name).exists() for name in FILE_NAMES):
        raise FileExistsError("Existing training-length study results")

    with TemporaryDirectory(prefix="west_training_length_", dir=args.data) as temporary:
        work = Path(temporary)
        run(args.project, args.data, work)
        if args.verify:
            digests = {}
            for name in FILE_NAMES:
                payload = (work / name).read_bytes()
                if payload != (HERE / name).read_bytes():
                    raise ValueError(f"Independent CPU repeat differs in {name}.")
                digests[name] = sha256(payload).hexdigest()
            save(HERE / "verification.json", {"byte_exact": digests, "formal_confirmation_scored": False})
        else:
            for name in FILE_NAMES:
                (work / name).replace(HERE / name)


if __name__ == "__main__":
    main()
