"""Run the existing frozen-candidate training and scoring with local-axis features."""

import argparse
import importlib.util
from pathlib import Path

from axis_features import ARMS, HERE


def load_rank():
    path = HERE.parent / "west_nested_rd_rerank" / "rank.py"
    spec = importlib.util.spec_from_file_location("axis_rank", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("calibrate", "evaluate"))
    cli.add_argument("data", type=Path)
    args = cli.parse_args()
    load_rank().run(args.stage, args.data, HERE, ARMS, "joint")

