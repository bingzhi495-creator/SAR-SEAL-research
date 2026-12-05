"""Score held-out half-window confirmation across the full July proposal complement."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.fft import fft, fftshift
from scipy.ndimage import uniform_filter1d

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "west_july_shortlist_local_rd"
spec = spec_from_file_location("full_july_shortlist", SOURCE / "study.py")
previous = module_from_spec(spec)
spec.loader.exec_module(previous)
prior = previous.prior
import vh_reader as reader

HALF = 32
FFT = 64
WRONG = 8
HALF_NAMES = ("cross_same", "cross_shifted", "joint_same", "independent_peaks",
              "cross_same_tolerance", "cross_shifted_tolerance")
METHODS = ("old_rank", "pool3_full_frequency", *HALF_NAMES)


def half_scores(samples):
    x = samples.reshape(len(samples), 2, HALF, 17).astype(np.complex128)
    x *= np.hanning(HALF)[None, None, :, None]
    spectra = abs(fftshift(fft(x, n=FFT, axis=2, norm="ortho"), axes=2)) ** 2
    guard = np.concatenate((spectra[:, :, :, :4], spectra[:, :, :, 13:]), axis=3)
    os = np.sort(guard, axis=3)[:, :, :, 5]
    background = uniform_filter1d(os, 3, axis=2, mode="wrap")
    numerator = uniform_filter1d(spectra, 3, axis=2, mode="wrap")
    numerator = uniform_filter1d(numerator, 3, axis=3, mode="nearest")[:, :, :, 7:10].max(axis=3)
    floor = np.maximum(spectra.mean(axis=(2, 3), keepdims=True)[..., 0] * 1e-12, np.finfo(float).tiny)
    contrast = 10 * np.log10(np.maximum(numerator, floor) / np.maximum(background, floor))
    frequency = contrast.argmax(axis=2)
    row = np.arange(len(samples))

    def cross(delta, local):
        values = []
        for fit, held in ((0, 1), (1, 0)):
            target = (frequency[:, fit] + delta) % FFT
            offsets = (-1, 0, 1) if local else (0,)
            values.append(np.maximum.reduce([contrast[row, held, (target+d) % FFT] for d in offsets]))
        return np.minimum(*values)

    return np.column_stack((cross(0, False), cross(WRONG, False),
                            contrast.min(axis=1).max(axis=1), contrast.max(axis=2).min(axis=1),
                            cross(0, True), cross(WRONG, True)))


def scope_readout(r, project, data, day, rows):
    """Reuse raw crop choice; put compact measured values in in-memory slots."""
    original = reader.rd_window

    def pack(samples):
        db, support = original(samples)
        out = np.full((len(samples), 64, 17), np.nan, dtype=np.float32)
        if support.any():
            # Exactly reproduce existing scores evaluated on the old float32 RD image.
            whole = previous.local_scores(db[support])[:, -1]
            half = half_scores(samples[support])
            record = out.reshape(len(samples), -1)
            record[support, 0] = 1.
            record[support, 1:2+len(HALF_NAMES)] = np.column_stack((whole, half))
        return out, support

    with patch.object(reader, "rd_window", pack):
        out = reader.measure(r, project, data, day, rows, pulses=64, columns=17)
    return out.reshape(len(out), -1)[:, :2+len(HALF_NAMES)].copy()


def rankings(r, project, data, day, root, last):
    baseline, lanes, _, _, receipt = prior.prepare(
        r, project, data, day, root["original_cutoffs"]["raw_high"])
    if json.loads(json.dumps(receipt)) != root["by_day"][day]:
        raise ValueError("Published original support check changed")
    archive = {name: lanes[previous.LANE][name] for name in previous.ARMS}
    points = prior.unique(np.vstack(tuple(archive.values())))[:, 1:]
    readout = scope_readout(r, project, data, day, points)
    available = np.isfinite(readout).all(axis=1)
    index = {tuple(point): i for i, point in enumerate(points[available])}
    if (len(points), len(index)) != (last["unique_positions"], last["verified_short_windows"]):
        raise ValueError("Full short-window support changed")
    observed = readout[available, 1:]
    measured, scored, facts = {}, {}, {}
    for arm, group in archive.items():
        measured[arm] = np.array([row for row in group if tuple(row[1:]) in index])
        registered = last["branches"][arm]
        if len(measured[arm]) != registered["measured"]:
            raise ValueError("Candidate-source native window counts changed")
        values = observed[np.array([index[tuple(row)] for row in measured[arm][:, 1:]])]
        values = np.column_stack((measured[arm][:, 0], values))
        scored[arm] = {}
        for j, name in enumerate(METHODS):
            ordered = prior.ordered(np.column_stack((values[:, j], measured[arm][:, 1:])))
            shortlist = prior.spread(ordered, max(previous.BUDGETS))
            if len(shortlist) != max(previous.BUDGETS):
                raise ValueError("Equal query budget changed")
            scored[arm][name] = shortlist
            if name in ("old_rank", "pool3_full_frequency"):
                if previous.list_fingerprint(shortlist) != registered["checks"][name]:
                    raise ValueError(f"Prior rank changed for {day}/{arm}/{name}")
        facts[arm] = {k: previous.list_fingerprint(v) for k, v in scored[arm].items()}
    print(day, "verified full windows", len(index), "heads", len(METHODS), flush=True)
    return baseline, archive, measured, scored, facts


def run(project, data, output):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    engine = SimpleNamespace(**runpy.run_path(str(prior.PUBLIC / "rd_native_spectral_filter" / "rd_filter.py")))
    original = prior.read(previous.PARENT / "lock.json")
    source = prior.read(SOURCE / "lock.json")
    packs = {day: rankings(engine, project, data, day, original, source["by_day"][day]) for day in prior.DAYS}
    lock = output / "lock.json"
    prior.write(lock, dict(protocol_sha256=prior.sha(HERE / "PROTOCOL_ZH.md"),
                           prior_lock_sha256=prior.sha(SOURCE / "lock.json"),
                           commitments={day: p[-1] for day, p in packs.items()},
                           labels_read_before_lock=False, no_late_reads=True,
                           formal_confirmation_scored=False))
    print("Both-half shortlist locked before July reference scoring.", flush=True)
    with patch.object(previous, "METHODS", METHODS):
        by_day = {day: previous.score_day(engine, project, data, day, p, original["original_cutoffs"])
                  for day, p in packs.items()}
        summary = previous.aggregate(by_day, packs)
    published = prior.read(SOURCE / "results.json")
    for arm, methods in summary.items():
        for name in ("old_rank", "pool3_full_frequency"):
            if methods[name] != published["budgets_and_roles"][arm][name]:
                raise ValueError(f"Prior shortlist benchmark changed for {arm}/{name}")
        print(arm, {m: {k: values["raw_high"][k]["added_roles"]
                        for k in ("12", "32", "64")} for m, values in methods.items()}, flush=True)
    prior.write(output / "results.json", dict(
        lock_sha256=prior.sha(lock), budgets_and_roles=summary, by_day=by_day,
        total_native_short_windows=31069, reference_ships=88, area_km2=1230.6768,
        reproduced_old_controls=True, formal_confirmation_scored=False,
        new_model_training_executed=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    names = ("lock.json", "results.json")
    if any((HERE / name).exists() != args.verify for name in names):
        raise ValueError("Use --verify only when original receipts exist")
    with TemporaryDirectory(prefix="west_half_confirm_", dir=args.data) as work:
        folder = Path(work)
        run(args.project, args.data, folder)
        if args.verify:
            if any((folder / f).read_bytes() != (HERE / f).read_bytes() for f in names):
                raise ValueError("Independent anonymous readouts differ")
            prior.write(HERE / "verification.json", dict(
                byte_exact={name: prior.sha(folder / name) for name in names},
                formal_confirmation_scored=False))
        else:
            for name in names:
                (folder / name).replace(HERE / name)


if __name__ == "__main__":
    main()
