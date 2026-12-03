"""Run 100, 160, and 300 full-batch epochs on identical 64-pulse candidates."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from math import isclose
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "west_pulse_mamba"
BUDGETS = (100, 160, 300)
FEATURE_DAYS = ("20200724", "20200824", "20200910")
OUTPUTS = ("lock.json", "results.json")
sys.path.insert(0, str(SOURCE))
import pulse_model
from compare_locked import run as common_threshold


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")


def agrees(current, previous):
    if isinstance(current, dict) and isinstance(previous, dict):
        return current.keys() == previous.keys() and all(agrees(current[k], previous[k]) for k in previous)
    if isinstance(current, list) and isinstance(previous, list):
        return len(current) == len(previous) and all(agrees(a, b) for a, b in zip(current, previous))
    if isinstance(current, float) and isinstance(previous, float):
        return isclose(current, previous, rel_tol=0., abs_tol=1e-6)
    return current == previous


def require_repeat(current, previous, name):
    if not agrees(current, previous):
        raise ValueError(f"The 160-epoch replay differs from the published {name}.")


def prepare_cache(data, folder):
    for day in FEATURE_DAYS:
        name = f"{day}_features.npz"
        os.link(data / SOURCE.name / name, folder / name)


def study(data, deps, dest):
    protocol = sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()
    calibration, training, evaluated = {}, {}, {}
    with ExitStack() as resources:
        folders = {}
        for epochs in BUDGETS:
            folder = Path(resources.enter_context(TemporaryDirectory(prefix=f"rd_mamba_{epochs}_", dir=data)))
            folders[epochs] = folder
            prepare_cache(data, folder)
            print(f"Fitting {epochs} full-batch epochs and locking July thresholds.", flush=True)
            pulse_model.run(data, deps, "calibrate", folder=folder, updates=epochs)
            receipt = read(folder / "training.json")
            assert receipt["updates"] == epochs and sum(receipt["trained_roles"].values()) == 204
            if epochs == 160:
                previous = read(SOURCE / "training.json")
                for name, seeds in previous["architectures"].items():
                    for seed, report in seeds.items():
                        for field in ("parameters", "initial_loss", "final_update_loss"):
                            require_repeat(receipt["architectures"][name][seed][field], report[field],
                                           f"{name} {seed} {field}")
            training[epochs] = receipt
            calibration[epochs] = read(folder / "thresholds.json")

        require_repeat(calibration[160], read(SOURCE / "thresholds.json"), "July calibration")
        lock_path = dest / "lock.json"
        write(lock_path, dict(protocol_sha256=protocol, thresholds_by_epoch=calibration,
                              formal_confirmation_scored=False))
        digest = sha256(lock_path.read_bytes()).hexdigest()
        print("All July thresholds locked before historical late-day evaluation.", flush=True)

        for epochs, folder in folders.items():
            pulse_model.run(data, deps, "evaluate", folder=folder)
            common_threshold(data, folder)
            pooled = read(folder / "pooled.json")
            common = read(folder / "common_cutoff.json")
            if epochs == 160:
                require_repeat(pooled, read(SOURCE / "pooled.json"), "late pooled scores")
                require_repeat(common["results"], read(SOURCE / "common_cutoff.json")["results"],
                               "common-threshold scores")
            receipt = training[epochs]
            fit_records = receipt["architectures"]
            runtime = {name: {seed: row.pop("training_seconds") for seed, row in runs.items()}
                       for name, runs in fit_records.items()}
            epoch_lock = sha256((folder / "thresholds.json").read_bytes()).hexdigest()
            assert epoch_lock == common.pop("july_lock_sha256")
            evaluated[epochs] = dict(training=receipt, samples_per_arm_seed=epochs * 204,
                                     fixed_july_threshold=common, pooled=pooled)
            write(dest / f"runtime_{epochs}.json", runtime)

    assert sha256(lock_path.read_bytes()).hexdigest() == digest
    write(dest / "results.json", dict(lock_sha256=digest, budgets=evaluated,
                                    prior_160_reproduced=True, formal_confirmation_scored=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="existing ordinary public-research data directory")
    parser.add_argument("--deps", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    data = args.data.resolve(strict=True)
    if args.deps:
        args.deps = args.deps.resolve(strict=True)
    if not args.verify and any((HERE / name).exists() for name in OUTPUTS):
        raise FileExistsError("Existing study outputs")
    with TemporaryDirectory(prefix="rd_mamba_receipts_", dir=data) as temporary:
        dest = Path(temporary)
        study(data, args.deps, dest)
        if args.verify:
            for name in OUTPUTS:
                if (dest / name).read_bytes() != (HERE / name).read_bytes():
                    raise ValueError(f"Independent byte verification failed for {name}.")
            write(HERE / "verification.json", dict(
                byte_exact={name: sha256((HERE / name).read_bytes()).hexdigest() for name in OUTPUTS},
                formal_confirmation_scored=False))
        else:
            for name in (*OUTPUTS, *(f"runtime_{n}.json" for n in BUDGETS)):
                (dest / name).replace(HERE / name)


if __name__ == "__main__":
    main()
