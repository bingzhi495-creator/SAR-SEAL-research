"""Freeze July wake readouts before replaying the late development acquisitions."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "west_grd_polar_expanded"))
import eval_expanded as replay_engine
from train_wake import ARMS, fit, open_bank, scores


def coverage(bank):
    high = bank.calls[:, 0] >= replay_engine.ORIGINAL_HIGH
    return dict(candidates=len(high), single_vh=int(bank.solo.sum()), paired=int(bank.ready.sum()),
                wake=int(bank.wake_ready.sum()), above_original_high=int(high.sum()),
                single_vh_high=int(np.sum(high & bank.solo)),
                paired_high=int(np.sum(high & bank.ready)),
                wake_high=int(np.sum(high & bank.wake_ready)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "replay", "verify"))
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    replay_engine.HERE = HERE
    replay_engine.fit, replay_engine.open_bank, replay_engine.scores = fit, open_bank, scores
    replay_engine.coverage = coverage
    replay_engine.HEADS = ARMS
    active = ("single_vh_weak", *ARMS)
    replay_engine.ACTIVE = active
    replay_engine.ARMS = ("original", "catalogue", *active, *("catalogue_" + mode for mode in active))
    lock = HERE / "lock.json"
    if args.phase == "calibrate":
        replay_engine.calibrate(args.data, args.project, lock)
    elif args.phase == "replay":
        replay_engine.replay(args.data, args.project, lock, HERE / "results.json")
    else:
        replay_engine.verify(args.data, args.project)
