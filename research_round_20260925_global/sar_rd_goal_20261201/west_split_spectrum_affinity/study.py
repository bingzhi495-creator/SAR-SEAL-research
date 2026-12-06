"""Measure cross-half distributional Doppler affinity on five measured slant bins."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "west_held_multitaper_line"
ARMS = ("aligned", "offset_minus_32", "offset_plus_32")
LIMITS = (-.20, -.10, -.05, 0., .05, .10, .20)
FILES = ("lock.json", "results.json")
FFT = 128


def spectral_views(raw):
    signal = np.asarray(raw, dtype=np.complex128)
    if (signal.ndim != 3 or signal.shape[1] not in (32, 64)
            or signal.shape[2] != 5 or not np.isfinite(signal).all()):
        raise ValueError("Expected five measured columns of 32 or 64 finite pulses")
    count, length, _ = signal.shape
    half = length // 2
    parts = signal.reshape(count, 2, half, 5)
    window = np.hanning(half)[None, None, :, None]
    power = abs(np.fft.fft(parts * window, n=FFT, axis=2)) ** 2
    norm = power.sum(axis=2, keepdims=True)
    usable = (norm[..., [0, 2, 4]] > 0).all(axis=(1, 2, 3))
    unit = np.sqrt(np.divide(power[usable], norm[usable], out=np.zeros_like(power[usable]),
                             where=norm[usable] > 0))
    center = unit[..., 2]
    guard = (unit[..., 0] + unit[..., 4]) / 2
    result = np.full((count, len(ARMS)), np.nan)
    for i, offset in enumerate((0, -32, 32)):
        second_center = np.roll(center[:, 1], offset, axis=1)
        second_guard = np.roll(guard[:, 1], offset, axis=1)
        match = (center[:, 0] * second_center).sum(axis=1)
        cross = ((center[:, 0] * second_guard).sum(axis=1)
                 + (guard[:, 0] * second_center).sum(axis=1)) / 2
        result[usable, i] = match - cross
    return result


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("project", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if any((HERE / name).exists() != args.verify for name in FILES):
        raise ValueError("Check fixed affinity receipts before execution")
    original = runpy.run_path(str(BASE / "study.py"))
    values = {"HERE": HERE, "ARMS": ARMS, "LIMITS": LIMITS, "line_views": spectral_views}
    with TemporaryDirectory(prefix="west_split_spectrum_", dir=args.data) as tmp:
        output = Path(tmp)
        with patch.dict(original["run"].__globals__, values):
            original["run"](args.project, args.data, output)
        for name in FILES:
            target = HERE / name
            actual = output / name
            if args.verify:
                if actual.read_bytes() != target.read_bytes():
                    raise ValueError(f"Independent spectrum affinity replay diverged: {name}")
            else:
                actual.replace(target)
        if args.verify:
            verification = dict(byte_exact={name: sha256((HERE / name).read_bytes()).hexdigest()
                                            for name in FILES}, formal_confirmation_scored=False)
            (HERE / "verification.json").write_text(json.dumps(verification, indent=2) + "\n",
                                                    encoding="utf-8")


if __name__ == "__main__":
    main()
