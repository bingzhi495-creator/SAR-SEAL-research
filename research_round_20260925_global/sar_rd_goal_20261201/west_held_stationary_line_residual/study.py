"""Measure held stationary-line residuals on the fixed West Africa RD point."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "west_stationary_center_coherence"
ARMS = ("stationary_residual", "minus_offset", "plus_offset", "power")
LIMITS = (-12., -9., -6., -3., 0., 3., 6.)
DIAGNOSTICS = (0., -3., -6.)
FILES = ("lock.json", "results.json")
WINDOW = np.hanning(32)
PULSES = np.arange(32)
NEAR = np.arange(-2, 3)
OFFSETS = np.array([0, -16, 16])
GUARD = np.r_[0:5, 12:17]
BANK = np.exp(-2j * np.pi * (NEAR[:, None] + OFFSETS[None, :, None].reshape(3, 1, 1))
              * PULSES / 128)


def measure(crops):
    data = np.asarray(crops, dtype=np.complex128).reshape(-1, 2, 32, 17)
    weighted = data * WINDOW[None, None, :, None]
    energy = np.sum(np.square(np.abs(data)) * WINDOW[None, None, :, None], axis=2)
    fit_power = np.square(np.abs(np.einsum("bhlr,ofl->bhofr", weighted, BANK))) / WINDOW.sum()
    chosen = fit_power[:, :, 0, :, 7:10].sum(axis=-1).argmax(axis=2)
    i, h, a = np.arange(len(data))[:, None, None], np.arange(2)[None, :, None], np.arange(3)[None, None, :]
    removed = fit_power[i, h, a, chosen[:, ::-1, None]]
    remaining = np.maximum(energy[:, :, None, :] - removed, 0.0)
    fields = np.concatenate((remaining, energy[:, :, None, :]), axis=2)
    floor = np.maximum(energy.mean(axis=-1) * 1e-12, np.finfo(float).tiny)[:, :, None]
    center = np.maximum(fields[..., 7:10].mean(axis=-1), floor)
    guard = np.maximum(np.median(fields[..., GUARD], axis=-1), floor)
    protection = (10 * (np.log10(center) - np.log10(guard))).min(axis=1)
    return -protection


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any((HERE / name).exists() != args.verify for name in FILES):
        raise ValueError("Check first-run or verification receipts")
    run = runpy.run_path(str(BASE / "study.py"))["run"]
    contract = {
        "HERE": HERE,
        "ARMS": ARMS,
        "THRESHOLDS": LIMITS,
        "DIAGNOSTIC_THRESHOLDS": DIAGNOSTICS,
        "measure": measure,
    }
    with TemporaryDirectory(prefix="west_held_stationary_", dir=args.data) as container:
        scratch = Path(container)
        with patch.dict(run.__globals__, contract):
            run(args.project, args.data, scratch)
        for name in FILES:
            current = scratch / name
            reference = HERE / name
            if args.verify:
                if current.read_bytes() != reference.read_bytes():
                    raise ValueError(f"Independent stationary residual replay disagreed: {name}")
            else:
                current.replace(reference)
    if args.verify:
        receipt = {"byte_exact": {name: sha256((HERE / name).read_bytes()).hexdigest() for name in FILES},
                   "formal_confirmation_scored": False}
        (HERE / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
