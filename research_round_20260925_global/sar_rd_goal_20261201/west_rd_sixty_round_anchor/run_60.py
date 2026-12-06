"""Run the matched 60-equivalent-round budget on the existing RD head."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_rd_training_length_profile"))
import length

ROUNDS = 60
FILES = ("lock.json", "results.json")


def pair_receipts(project, data, work):
    length.run_budget(project, data, work, ROUNDS)
    lock = length.read(work / "lock.json")
    profile = length.read(PUBLIC / "west_rd_training_length_profile" / "lock.json")["budgets"]["100"]
    if set(lock) != set(profile):
        raise ValueError("The training-length lock changed its schema.")
    training = lock["training"]
    details = training["details"]
    arms = length.train_cutoff.ARMS
    if (training["per_day"] != profile["training"]["per_day"]
            or training["seed_order"] != profile["training"]["seed_order"]
            or training["batch_size"] != 24
            or details["parameters"] != 337
            or details["updates"] != 418
            or details["sample_slots"] != 10032
            or set(details["last_batch_losses"]) != set(arms)):
        raise ValueError("The fit did not match the preset 60-round budget.")
    result = length.read(work / "results.json")
    comparison = length.read(PUBLIC / "west_rd_training_length_profile" / "results.json")["budgets"]["100"]
    if (result["previous_point"] != comparison["previous_point"]
            or result["coverage"] != comparison["coverage"]):
        raise ValueError("The historical baseline or common support changed.")
    lock["local_protocol_sha256"] = sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()
    length.save(work / "lock.json", lock)
    result["lock_sha256"] = sha256((work / "lock.json").read_bytes()).hexdigest()
    result["common_half"] = length.read(work / "common_half.json")
    length.save(work / "results.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any((HERE / name).exists() != args.verify for name in FILES):
        raise FileExistsError("Check for the existing 60-round receipts.")
    with TemporaryDirectory(prefix="west_rd_sixty_", dir=args.data) as scratch:
        work = Path(scratch)
        pair_receipts(args.project, args.data, work)
        if args.verify:
            digests = {}
            for name in FILES:
                receipt = (work / name).read_bytes()
                if receipt != (HERE / name).read_bytes():
                    raise ValueError(f"Repeated fit changed {name}.")
                digests[name] = sha256(receipt).hexdigest()
            length.save(HERE / "verification.json", {
                "byte_exact": digests, "formal_confirmation_scored": False,
            })
        else:
            for name in FILES:
                (work / name).replace(HERE / name)


if __name__ == "__main__":
    main()
