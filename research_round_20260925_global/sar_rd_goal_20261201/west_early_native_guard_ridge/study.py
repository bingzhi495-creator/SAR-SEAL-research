"""Transport the frozen near-frequency guard to older native VH apertures."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INHERITED = ROOT / "west_adaptive_guard_ridge_prediction"
ROSTER = ROOT / "west_early_shared_guard" / "guard_admission.py"
LONG = ROOT / "west_long_aperture_physical_guard" / "study.py"
SUPPORT = ROOT / "west_short_vh_parent_support" / "study.py"
APERTURE = ROOT / "west_native_pulse_influence" / "study.py"
EXPECTED = {"flat": .8, "reflected_slope": .7, "sloped": .7, "quarter_prf": None}
OUTPUTS = ("lock.json", "results.json")


def save(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def counts(label, mask):
    return {"ship": int((label & mask).sum()), "explicit_nonship": int((~label & mask).sum())}


def run(project, data, output):
    parent = SimpleNamespace(**runpy.run_path(str(INHERITED / "study.py")))
    long = SimpleNamespace(**runpy.run_path(str(LONG)))
    support = runpy.run_path(str(SUPPORT))["parent_sample"]
    reader = runpy.run_path(str(APERTURE))["reader"]()
    roster = runpy.run_path(str(ROSTER))
    locked = json.loads((INHERITED / "lock.json").read_bytes())["selected"]
    if {a: None if v is None else float(v) for a, v in locked.items()} != EXPECTED:
        raise ValueError("Historical guard threshold differs from preregistration")
    receipt = {}
    for name in ("PROTOCOL_ZH.md",):
        receipt[name] = digest(HERE / name)
    for name in ("lock.json", "study.py"):
        receipt["inherited_" + name] = digest(INHERITED / name)
    save(output / "lock.json", dict(gates=EXPECTED, apertures=long.LENGTHS,
                                   days=roster["DAYS"], receipts=receipt,
                                   formal_confirmation_scored=False))
    import sys
    sys.path.insert(0, str(ROOT / "west_short_vh_guard_iq_prediction"))
    import guard_iq

    lengths_seen = {}

    def measure_at(radar, source_dir, day, xy, lon, lat, zone, *, expected_product):
        def get_positions(*_):
            return xy, lon, lat, zone

        def get_chips(*_):
            return guard_iq.chip_centers(radar, source_dir, day, xy, lon, lat, zone,
                                         expected_product=expected_product)

        locations = {"ground_positions": get_positions, "chip_centers": get_chips,
                     "BASE": SimpleNamespace(source_dir=lambda *_: source_dir)}
        empty_calls = np.zeros((len(xy), 3))
        with patch.dict(long.measured.__globals__, {"features": parent.measure, "ARMS": parent.ARMS}):
            values, _ = long.measured(locations, support, radar, project, data, day, empty_calls)
        available = np.isfinite(values).all(axis=2)
        first = available.argmax(axis=1)
        lengths_seen[day] = np.where(available.any(axis=1), np.asarray(long.LENGTHS)[first], 0)
        return values[np.arange(len(values)), first]

    with patch.object(guard_iq, "measure_at", measure_at):
        _, cohort = roster["admit"](project, data)
    labels = cohort["labels"]
    dates = cohort["days"]
    f = cohort["features"]
    if counts(labels, np.ones(len(labels), bool)) != {"ship": 142, "explicit_nonship": 54}:
        raise ValueError("Unexpected ordinary roster")
    observed = np.isfinite(f).all(axis=1)
    summaries = {}
    for cohort_id in (*roster["DAYS"], "combined"):
        selected = (dates == cohort_id) if cohort_id != "combined" else np.ones(len(labels), bool)
        summaries[cohort_id] = {
            "all": counts(labels, selected),
            "observed": counts(labels, selected & observed),
            "excluded_by_frozen_gates": {
                a: counts(labels, selected & (f[:, column] > EXPECTED[a]))
                if EXPECTED[a] is not None else counts(labels, np.zeros(len(labels), bool))
                for column, a in enumerate(parent.ARMS)
            },
        }
        if cohort_id != "combined":
            sums = lengths_seen[cohort_id]
            summaries[cohort_id]["each_longest_aperture"] = {
                n: counts(labels[selected], sums == n) for n in (*long.LENGTHS, 0)
            }
    save(output / "results.json", dict(scope=summaries, upstream_lock_sha256=digest(INHERITED / "lock.json"),
                                       local_lock_sha256=digest(output / "lock.json"),
                                       training_updates=0, formal_confirmation_scored=False))
    print(summaries["combined"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any((HERE / name).exists() != args.verify for name in OUTPUTS):
        parser.error("Existing receipts do not match requested mode")
    with TemporaryDirectory(prefix="west_early_native_guard_ridge_", dir=args.data) as temp:
        output = Path(temp)
        run(args.project, args.data, output)
        for name in OUTPUTS:
            if args.verify:
                if (HERE / name).read_bytes() != (output / name).read_bytes():
                    raise ValueError(f"Independent replay differs in {name}")
            else:
                (output / name).replace(HERE / name)
    if args.verify:
        save(HERE / "verification.json", {
            "byte_exact": {name: digest(HERE / name) for name in OUTPUTS},
            "formal_confirmation_scored": False,
        })


if __name__ == "__main__":
    main()
