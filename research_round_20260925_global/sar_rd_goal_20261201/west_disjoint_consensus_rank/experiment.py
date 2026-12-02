"""Run the existing fixed-proposal study with disjoint observed pulse summaries."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
NESTED = HERE.parent / "west_nested_rd_rerank"
sys.path[:0] = [str(NESTED), str(HERE.parent / "west_disjoint_consensus_probe")]
import features as bank
from extract import extract, VIEWS

READOUTS = ("center64", "whole256", "median", "second_highest", "occurrence",
            "offset_median", "offset_second_highest")


def feature_vector(channels, parameters, coordinate, widths):
    physical = [extract(a, p, *coordinate)[0]
                for a, p in zip(channels, parameters, strict=True)]
    rows = []
    for name in widths:
        wrong = name.startswith("offset_")
        view = name.removeprefix("offset_")
        i = VIEWS.index(view)
        rows.append(np.concatenate([sample[int(wrong), i] for sample in physical]))
    return np.stack(rows)


def load_nested(filename, name):
    spec = importlib.util.spec_from_file_location(name, NESTED / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_common_statistics(data):
    rows = 0
    error = 0.
    for day in ("20200724", "20200824", "20200910"):
        with (
            np.load(data / HERE.name / f"{day}_features.npz", allow_pickle=False) as current,
            np.load(data / NESTED.name / f"{day}_features.npz", allow_pickle=False) as previous,
        ):
            for scope in (("train", "full") if day == "20200724" else ("full", "sub")):
                for key in ("calls", "measured", "nominal"):
                    name = scope + "_" + key
                    np.testing.assert_array_equal(current[name], previous[name])
                present = current[scope+"_measured"]
                a = current[scope+"_features"][present][:, (0, 1)][:, :, (1, 3)]
                b = previous[scope+"_features"][present][:, (0, 2)][:, :, (1, 3)]
                error = max(error, float(np.max(abs(a-b))))
                rows += a.size
    assert error < 1e-7
    previous_summary = json.loads((NESTED / "pooled.json").read_bytes())
    current_summary = json.loads((HERE / "pooled.json").read_bytes())
    assert all(current_summary[scope]["models"]["scalar"] == family["models"]["scalar"]
               for scope, family in previous_summary.items())
    path = HERE / "verification.json"
    report = json.loads(path.read_bytes())
    report.update(previous_central_and_whole_aperture_center_fractions_compared=rows,
                  maximum_fraction_difference=error, previous_scalar_control_reproduced=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("features", "calibrate", "evaluate", "verify"))
    cli.add_argument("data", type=Path)
    cli.add_argument("--date", choices=("20200724", "20200824", "20200910"))
    args = cli.parse_args()
    if args.stage == "features":
        if not args.date:
            cli.error("features requires --date")
        (args.data / HERE.name).mkdir(exist_ok=True)
        bank.scan_day(args.data, args.date, HERE, READOUTS, feature_vector)
    elif args.stage == "verify":
        load_nested("verify.py", "verify_nested_scores").check(
            args.data, HERE, READOUTS, "second_highest")
        verify_common_statistics(args.data)
    else:
        load_nested("rank.py", "rank_nested_apertures").run(
            args.stage, args.data, HERE, READOUTS, "second_highest")
