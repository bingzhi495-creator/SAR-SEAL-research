"""Synthetic disjoint range-band tests and label-free real-window admission."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PULSE_HALVES = (slice(0, 56), slice(72, 128))
FOLDS = ((0, 0), (0, 1), (1, 0), (1, 1))
DAYS = ("20200724", "20200824", "20200910")
WIDTHS = (33, 65)
DISTANCES = (.75, 1.5, 3., 6.)


def frequencies(width):
    bins = np.fft.fftfreq(width)
    return tuple((sign * bins >= .12) & (sign * bins <= .375) for sign in (-1, 1))


def range_transfer(bins, calibrated):
    envelope = np.where(abs(bins) <= .43, .85 + .14 * np.cos(np.pi * bins / .43), 0.)
    phase = 2 * np.pi * (.38 * bins + 1.4 * bins**2) if calibrated else 0.
    return envelope * np.exp(1j * phase)


def dictionary(width, positions, *, calibrated=True, source_sign=None):
    longer = 256
    bins = np.fft.fftfreq(longer)
    t = np.arange(128) - 63.5
    track = np.asarray(positions)[:, None] + (.004 * t + .00004 * t**2)[None, :]
    carrier = np.exp(2j * np.pi * (.035 * t + .00068 * t**2))
    transfer = range_transfer(bins, calibrated)
    if source_sign is not None:
        transfer = transfer * ((source_sign * bins >= .12) & (source_sign * bins <= .375))
    spectra = carrier[None, :, None] * transfer[None, None, :] * np.exp(
        -2j * np.pi * track[:, :, None] * bins[None, None, :])
    profiles = np.fft.fftshift(np.fft.ifft(spectra, axis=-1, norm="ortho"), axes=-1)
    return profiles[..., longer // 2 - width // 2:longer // 2 + width // 2 + 1]


def sampled(x, pulse_range, band):
    crop = x[..., pulse_range, :]
    return np.fft.fft(crop * np.hanning(crop.shape[-1]), axis=-1, norm="ortho")[..., band]


def relative_error(target, fitted):
    delta = target - fitted
    return float(np.vdot(delta, delta).real / np.vdot(target, target).real)


def show_case(observations, centers, true_options, reflected_options, bands):
    centers = np.atleast_3d(centers[None]) if centers.ndim == 2 else centers
    output = []
    for time_id, band_id in FOLDS:
        train = (PULSE_HALVES[time_id], bands[band_id])
        hold = (PULSE_HALVES[1 - time_id], bands[1 - band_id])
        y = sampled(observations, *train).ravel()
        goal = sampled(observations, *hold).ravel()
        center_train = sampled(centers, *train).reshape(len(centers), -1)
        merit = abs(center_train.conj() @ y) ** 2 / (abs(center_train) ** 2).sum(axis=1)
        center_idx = int(np.argmax(merit))
        start = centers[center_idx:center_idx + 1]

        def fit(atoms):
            design = sampled(atoms, *train).reshape(len(atoms), -1).T
            beta = np.linalg.lstsq(design, y, rcond=None)[0]
            return design, beta, relative_error(y, design @ beta)

        _, beta, _ = fit(start)
        one = relative_error(goal, sampled(start, *hold).ravel() * beta[0])
        errors = [one]
        for options in (true_options, reflected_options):
            variants = [np.concatenate((start, alternative[None])) for alternative in options]
            fits = [fit(variant) for variant in variants]
            picked = min(range(len(fits)), key=lambda i: fits[i][2])
            beta = fits[picked][1]
            ending = sampled(variants[picked], *hold).reshape(2, -1).T
            errors.append(relative_error(goal, ending @ beta))
        output.append(errors)
    return np.mean(output, axis=0)


def describe(errors):
    one, true, reflected = np.asarray(errors).T
    gain = one - true
    return {
        "median_error_one": float(np.median(one)), "median_error_two_true_side": float(np.median(true)),
        "median_error_two_reflected_side": float(np.median(reflected)),
        "median_incremental_gain_true_side": float(np.median(gain)),
        "median_true_minus_reflected_advantage": float(np.median(reflected - true)),
        "true_beats_one": int((gain > 0).sum()), "true_beats_reflected": int((reflected > true).sum()),
        "replications": len(gain),
    }


def diagnostic():
    rng = np.random.default_rng(1203)
    cases = {}
    for width in WIDTHS:
        bands = frequencies(width)
        positions = np.array([0., *DISTANCES, *(-np.array(DISTANCES))])
        true_dict = dictionary(width, positions)
        wrong_dict = dictionary(width, positions, calibrated=False)
        leakage = []
        for index, sign in enumerate((-1, 1)):
            isolated = dictionary(width, [0., 6.], source_sign=sign)
            present = sampled(isolated, PULSE_HALVES[0], bands[index])
            contra = sampled(isolated, PULSE_HALVES[0], bands[1 - index])
            leakage.extend(((abs(contra)**2).sum(axis=(1, 2)) / (abs(present)**2).sum(axis=(1, 2))).tolist())
        center_band = sampled(true_dict, PULSE_HALVES[0], bands[0]).reshape(len(positions), -1)
        norms = np.linalg.norm(center_band, axis=1)
        correlation = abs(center_band[1:5].conj() @ center_band[0]) / (norms[1:5] * norms[0])
        tests = {}
        for distance_index, distance in enumerate((0., *DISTANCES)):
            groups = {"matched": [], "wrong_passband_phase": []}
            for repeat in range(16):
                sign = 1 if repeat % 2 else -1
                side, mirror = (slice(1, 5), slice(5, 9)) if sign > 0 else (slice(5, 9), slice(1, 5))
                source = true_dict[0].copy()
                if distance > 0:
                    idx = distance_index if sign > 0 else 4 + distance_index
                    source += .45 * np.exp(2j * np.pi * rng.random()) * true_dict[idx]
                source /= np.sqrt(np.mean(abs(source) ** 2))
                noise = (rng.normal(size=source.shape) + 1j * rng.normal(size=source.shape)) / np.sqrt(2)
                observed = source + 10 ** (-8. / 20) * noise
                for name, design in (("matched", true_dict), ("wrong_passband_phase", wrong_dict)):
                    groups[name].append(show_case(observed, design[0], design[side], design[mirror], bands))
            tests[str(distance)] = {name: describe(rows) for name, rows in groups.items()}
        cases[str(width)] = {
            "fft_bins_each": int(bands[0].sum()), "source_single_band_leakage_max_ratio": max(leakage),
            "center_to_offset_band_atom_coherence": dict(zip(map(str, DISTANCES), correlation.tolist())),
            "metrics": tests,
        }
    return cases


def support(project, data):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(PUBLIC / "west_short_cnn_scene"),
                    *(str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", ""))]
    from vh_reader import support_only

    engine = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    former = json.loads((PUBLIC / "west_short_cnn_scene/reader_verification.json").read_text(encoding="utf-8"))
    aggregate = {}
    for day in DAYS:
        calls = engine.engine.original(data, day, "full")
        high = calls[calls[:, 0] >= engine.CUT, 1:].astype(int)
        conformed = {}
        for width in WIDTHS:
            select = support_only(engine, project, data, day, high, pulses=128, columns=width)
            if width == 33:
                expected = former["days"][day]["scopes"]["full"]["128x33"]["admitted_original_high"]
                assert int(select.sum()) == expected
            else:
                assert np.all(~select | narrower)
            conformed[f"128x{width}"] = int(select.sum())
            narrower = select
        aggregate[day] = {"original_high": len(high), "admitted": conformed}
        print(day, aggregate[day], flush=True)
    return aggregate


def run(project, data):
    protocol = HERE / "PROTOCOL_ZH.md"
    lock = sha256(protocol.read_bytes()).hexdigest()
    measured = support(project, data)
    synthetic = diagnostic()
    return {
        "protocol_sha256": lock, "calibrated_real_score_executed": False,
        "identity_tables_read": False, "formal_confirmation_scored": False,
        "real_high_proposal_window_admission": measured, "synthetic": synthetic,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    text = json.dumps(run(args.project, args.data), indent=2, allow_nan=False) + "\n"
    output = HERE / "results.json"
    if args.verify:
        assert output.read_text(encoding="utf-8") == text
        (HERE / "verification.json").write_text(json.dumps({
            "byte_exact_results_sha256": sha256(output.read_bytes()).hexdigest(),
        }, indent=2) + "\n", encoding="utf-8")
    else:
        assert not output.exists()
        output.write_text(text, encoding="utf-8")
