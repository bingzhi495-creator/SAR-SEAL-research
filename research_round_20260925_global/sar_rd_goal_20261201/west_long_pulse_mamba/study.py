"""Compare extra measured aperture, longer input, and chronological quarters."""

import argparse
from itertools import permutations
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("conv", "short64", "repeat64", "shuffle256", "true256")
QUARTER_ORDERS = np.array(tuple(permutations(range(4)))[1:])


def long_inputs(arm, pulses, calls):
    if arm in ("conv", "true256"):
        return pulses
    short = pulses[:, 48:80]
    if arm == "short64":
        return short
    if arm == "repeat64":
        return np.tile(short, (1, 4, 1))
    if arm != "shuffle256":
        raise ValueError(f"Unknown input arm: {arm}")
    row, col = calls[:, 1:].astype("int64").T
    order = QUARTER_ORDERS[((row * 179424673) ^ (col * 106039)) % len(QUARTER_ORDERS)]
    quarters = pulses.reshape(len(pulses), 4, 32, pulses.shape[-1])
    return quarters[np.arange(len(quarters))[:, None], order].reshape(pulses.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "evaluate"))
    parser.add_argument("data", type=Path)
    parser.add_argument("--deps", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(HERE.parent / "west_pulse_mamba"))
    from pulse_model import run
    run(args.data, args.deps, args.stage, HERE, ARMS, long_inputs, norm_arm="short64")

