"""Measure repeating symmetric RD sidebands in ordinary historical VH windows."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parent / "west_quarter_guard_exchange"
FILES = ("lock.json", "results.json")
ARMS = ("symmetric_product", "offset_swapped", "phase_free", "full_only")
SIDEBAND_LIMITS = (.02, .04, .08, .16, .32, .64)
BACKGROUND_LIMITS = (12., 9., 6., 3., 0., -3.)
MATCHED = (.04, .08, .16)
OFFSETS = np.asarray((8, 12))
GUARD = np.r_[0:5, 12:17]
FFT_SIZE = 128


def measure(samples):
    wave = np.asarray(samples, dtype=np.complex128).reshape(-1, 64, 17)
    halves = wave.reshape(-1, 2, 32, 17)
    energy = (abs(halves) ** 2).sum(axis=2)
    side_columns = (7, 9)
    guard_energy = np.median(energy[..., GUARD], axis=2)
    eligible = ((energy[..., 8] > 0).all(axis=1) &
                (energy[..., side_columns].sum(axis=2) > 0).all(axis=1) &
                (guard_energy > 0).all(axis=1) &
                np.isfinite(wave).all(axis=(1, 2)))
    values = np.full((len(wave), len(ARMS)), np.nan)
    if not eligible.any():
        return values

    anchor = np.fft.fft(wave[eligible][..., side_columns] * np.hanning(64)[None, :, None],
                        n=FFT_SIZE, axis=1)
    frequency = (abs(anchor) ** 2).sum(axis=2).argmax(axis=1)
    central = np.fft.fft(halves[eligible, :, :, 8] * np.hanning(32), n=FFT_SIZE, axis=2)
    row = np.arange(len(central))[:, None]
    half = np.arange(2)[None, :]
    carrier = central[row, half, frequency[:, None]]
    keep = (abs(carrier) > 0).all(axis=1)
    upper = central[row[:, :, None], half[:, :, None], (frequency[:, None, None] + OFFSETS) % FFT_SIZE]
    lower = central[row[:, :, None], half[:, :, None], (frequency[:, None, None] - OFFSETS) % FFT_SIZE]
    carrier, upper, lower = carrier[keep], upper[keep], lower[keep]
    phase = carrier.conj() / abs(carrier)
    total = 2 * abs(carrier[..., None]) ** 2 + abs(upper) ** 2 + abs(lower) ** 2
    product = 2 * upper * lower * phase[..., None] ** 2 / total

    real = (product[:, 0] * product[:, 1].conj()).real.mean(axis=1)
    swapped = (product[:, 0] * product[:, 1, ::-1].conj()).real.mean(axis=1)
    amplitude = (abs(product[:, 0]) * abs(product[:, 1])).mean(axis=1)
    index = np.flatnonzero(eligible)[keep]
    low_contrast = -10 * (np.log10(energy[index, :, 8]) - np.log10(guard_energy[index])).mean(axis=1)
    values[index] = np.column_stack((np.sqrt(real.clip(min=0)), np.sqrt(swapped.clip(min=0)),
                                     np.sqrt(amplitude), low_contrast))
    return values


def run(project, data, output):
    upstream = runpy.run_path(str(UPSTREAM / "study.py"))["run"]
    with patch.dict(upstream.__globals__, dict(HERE=HERE, ARMS=ARMS, LIMITS=SIDEBAND_LIMITS,
                                              FULL_LIMITS=BACKGROUND_LIMITS, MATCHED=MATCHED,
                                              measure=measure)):
        upstream(project, data, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any((HERE / name).exists() != args.verify for name in FILES):
        parser.error("Check existing experiment receipts for this mode")
    with TemporaryDirectory(prefix="west_mirror_product_", dir=args.data) as scratch:
        output = Path(scratch)
        run(args.project, args.data, output)
        for name in FILES:
            produced = output / name
            saved = HERE / name
            if args.verify:
                if produced.read_bytes() != saved.read_bytes():
                    raise ValueError(f"Replay differs for {name}")
            else:
                produced.replace(saved)
    if args.verify:
        report = dict(byte_exact={name: sha256((HERE / name).read_bytes()).hexdigest() for name in FILES},
                      formal_confirmation_scored=False)
        (HERE / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
