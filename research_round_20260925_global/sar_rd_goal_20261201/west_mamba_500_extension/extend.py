"""Fit and lock the longer Mamba comparison on the original pulse candidates."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "west_mamba_length_profile"
sys.path.insert(0, str(PREVIOUS))
from duration import common_threshold, prepare_cache, pulse_model, read, write

EPOCHS = 500
OUTPUTS = ("lock.json", "results.json")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def study(data, deps, dest):
    previous = read(PREVIOUS / "results.json")
    assert digest(PREVIOUS / "lock.json") == previous["lock_sha256"]
    assert previous["budgets"]["300"]["training"]["updates"] == 300
    with TemporaryDirectory(prefix="rd_mamba500_fit_", dir=data) as scratch:
        work = Path(scratch)
        prepare_cache(data, work)
        pulse_model.run(data, deps, "calibrate", folder=work, updates=EPOCHS)
        training = read(work / "training.json")
        assert training["updates"] == EPOCHS and sum(training["trained_roles"].values()) == 204
        thresholds = work / "thresholds.json"
        inner_lock = digest(thresholds)
        lock = dest / "lock.json"
        write(lock, dict(protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"),
                         code_sha256=digest(Path(__file__)), baseline_results_sha256=digest(PREVIOUS / "results.json"),
                         updates=EPOCHS, thresholds=read(thresholds),
                         formal_confirmation_scored=False))
        locked = digest(lock)
        print(f"July calibration locked at {EPOCHS} updates: {locked}", flush=True)
        pulse_model.run(data, deps, "evaluate", folder=work)
        common_threshold(data, work)
        fixed = read(work / "common_cutoff.json")
        assert inner_lock == fixed.pop("july_lock_sha256") == digest(thresholds)
        assert digest(lock) == locked
        runtime = {name: {seed: row.pop("training_seconds") for seed, row in runs.items()}
                   for name, runs in training["architectures"].items()}
        write(dest / "runtime_500.json", runtime)
        write(dest / "results.json", dict(lock_sha256=locked, training=training,
                                         fixed_july_threshold=fixed, pooled=read(work / "pooled.json"),
                                         samples_per_arm_seed=EPOCHS * 204,
                                         formal_confirmation_scored=False))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--deps", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    data = args.data.resolve(strict=True)
    deps = args.deps.resolve(strict=True) if args.deps else None
    if not args.verify and any((HERE / name).exists() for name in OUTPUTS):
        raise FileExistsError("Existing study outputs")
    with TemporaryDirectory(prefix="rd_mamba500_receipts_", dir=data) as temp:
        dest = Path(temp)
        study(data, deps, dest)
        if args.verify:
            for name in OUTPUTS:
                if (dest / name).read_bytes() != (HERE / name).read_bytes():
                    raise ValueError(f"Independent byte verification failed for {name}")
            write(HERE / "verification.json",
                  dict(byte_exact={name: digest(HERE / name) for name in OUTPUTS},
                       formal_confirmation_scored=False))
        else:
            for name in (*OUTPUTS, "runtime_500.json"):
                (dest / name).replace(HERE / name)


if __name__ == "__main__":
    main()
