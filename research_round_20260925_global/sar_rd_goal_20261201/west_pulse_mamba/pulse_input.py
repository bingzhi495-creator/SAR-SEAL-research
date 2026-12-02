"""Convert range-migration-corrected 64-pulse native traces into physical tokens."""

import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "west_range_doppler_joint"))
from axis_features import CLOSE, FAR, scan


def tokens(corrected):
    """One relative-strength and two lag-correlation values per pulse pair."""
    center = corrected[:, 0]
    grouping = center.reshape(len(center), center.shape[1] // 2, 2, 9)
    power = (np.abs(grouping) ** 2).mean(axis=2)
    a, b = power[..., CLOSE].mean(axis=-1), power[..., FAR].mean(axis=-1)
    log_power = np.log10((a + 1e-30) / (b + 1e-30))
    sel = grouping[..., CLOSE]
    earlier, later = sel[:, :, 0], sel[:, :, 1]
    numerator = (later * np.conj(earlier)).sum(axis=2)
    scale = np.linalg.norm(earlier, axis=2) * np.linalg.norm(later, axis=2)
    coherence = numerator / np.maximum(scale, 1e-30)
    return np.stack((log_power, coherence.real, coherence.imag), axis=-1)


def join(first, second):
    return np.concatenate((first, second), axis=-1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("day", choices=("20200724", "20200824", "20200910"))
    args = cli.parse_args()
    (args.data/HERE.name).mkdir(exist_ok=True)
    scan(args.data, args.day, HERE, (32, 6), tokens, (32, 3), join, write_audit=False)

