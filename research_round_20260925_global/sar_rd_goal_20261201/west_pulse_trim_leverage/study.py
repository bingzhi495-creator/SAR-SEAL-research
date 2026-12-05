"""A cross-half fixed-frequency test of leverage from the four strongest pulses."""

import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
base = spec_from_file_location("_pulse_trim_replay", HERE.parent / "west_guard_conjugate_prediction/study.py")
shared = module_from_spec(base)
base.loader.exec_module(shared)


ARMS = ("original", "full_carrier", "shifted_trim", "strongest_trim")
HALF = 32
FFT_LENGTH = 64
TRIM = 4
SHIFT = 7


def estimates(windows):
    center = np.asarray(windows[..., 7:10], dtype=np.complex128)
    time = np.arange(HALF)
    taper = np.hanning(HALF)[None, :, None]
    halves = []
    for anchor, held in ((center[:, :HALF], center[:, HALF:]), (center[:, HALF:], center[:, :HALF])):
        spectral = np.fft.fft(anchor * taper, n=FFT_LENGTH, axis=1)
        index = np.argmax(np.sum(abs(spectral) ** 2, axis=2), axis=1)
        phase = np.exp(-2j * np.pi * index[:, None] * time[None, :] / FFT_LENGTH)
        aligned = held * phase[:, :, None]
        power = np.sum(abs(held) ** 2, axis=2)
        normalizer = np.mean(power, axis=1)
        strongest = np.argsort(power, axis=1, kind="stable")[:, -TRIM:]
        drop = np.zeros(power.shape, dtype=bool)
        np.put_along_axis(drop, strongest, True, axis=1)
        shifted = np.roll(drop, SHIFT, axis=1)

        def fraction(selection=None):
            total = aligned if selection is None else aligned * (~selection)[:, :, None]
            count = HALF if selection is None else HALF - TRIM
            return np.sum(abs(np.sum(total, axis=1) / count) ** 2, axis=1) / normalizer

        all_power = fraction()
        halves.append(np.column_stack((all_power, all_power - fraction(shifted), all_power - fraction(drop))))
    return np.mean(halves, axis=0)


def synthetic_checks():
    z = np.zeros((2, 64, 17), dtype=np.complex128)
    base = np.exp(2j * np.pi * 9 * np.arange(64) / FFT_LENGTH)
    z[:, :, 7:10] = base[None, :, None]
    z[1, np.r_[0:4, 32:36], 7:10] *= 6
    rows = estimates(z)
    np.testing.assert_allclose(rows[0], [1, 0, 0], atol=1e-14)
    np.testing.assert_allclose(estimates(z * (3 + 4j)), rows, atol=1e-14)
    np.testing.assert_allclose(estimates(np.roll(z, HALF, axis=1)), rows, atol=1e-14)
    assert rows[1, 2] > .2 and rows[1, 2] - rows[1, 1] > .35
    return rows.tolist()


def run(project, data, output):
    with patch.multiple(shared, HERE=HERE, ARMS=ARMS, estimates=estimates, synthetic_checks=synthetic_checks):
        shared.run(project, data, output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.verify:
        names = ("lock.json", "results.json")
        with TemporaryDirectory(prefix="verify_west_pulse_trim_") as scratch:
            output = Path(scratch)
            run(args.project, args.data, output)
            assert all((output / name).read_bytes() == (HERE / name).read_bytes() for name in names)
        receipt = {name: sha256((HERE / name).read_bytes()).hexdigest() for name in names}
        (HERE / "verification.json").write_text(json.dumps({"byte_exact": receipt}, indent=2) + "\n", encoding="utf-8")
    else:
        assert not (HERE / "lock.json").exists()
        run(args.project, args.data, HERE)
