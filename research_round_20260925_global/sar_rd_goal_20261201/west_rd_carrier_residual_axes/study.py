"""Measure carrier-oriented VH residuals and replay matched lightweight heads."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
spec = spec_from_file_location("west_signed_carrier", PUBLIC / "west_rd_signed_union/study.py")
signed = module_from_spec(spec)
spec.loader.exec_module(signed)
ARMS = ("known_physical", "fortyfive_axis", "matched_score_swap", "actual_carrier_axes")
GATES = {name: (name, "union") for name in ARMS}
FILES = ("lock.json", "results.json")
BINS = 128
HALF = 32
WIDTH = .25
CORE = np.r_[7:10]
GUARD = np.r_[0:5, 12:17]
HANN = np.hanning(HALF)
SOURCE_WIDTH = signed.prior.FEATURES
ORIGINAL = signed.prior.measurement
EXCHANGED = signed.prior.exchanged
MEASUREMENT_ORDER = ("20200719_train", "20200724_train", "20200719_cal",
                     "20200724_cal", "20200824_full", "20200910_full")
NAMES = ("core_average", "core_min", "guard_average", "guard_min")


def divide(x, y):
    return np.divide(x, y, out=np.zeros_like(x), where=y > 0)


def moment(train, test, start, check_start):
    power = abs(np.fft.fft(train[..., CORE] * HANN[None,:,None], n=BINS, axis=1))**2
    selected = power.sum(axis=-1).argmax(axis=1)
    cycles = -2j*np.pi*selected[:,None,None] / BINS
    tx = train*np.exp(cycles * (start + np.arange(HALF))[None,:,None])
    y = test*np.exp(cycles * (check_start + np.arange(HALF))[None,:,None])
    pilot = (tx * HANN[None,:,None]).sum(axis=1) / HANN.sum()
    unit_axis = divide(pilot.conj(), abs(pilot))
    residual = y - y.mean(axis=1, keepdims=True)
    residual_power = (abs(residual)**2).sum(axis=1)
    orientation = divide((residual**2).sum(axis=1) * unit_axis**2, residual_power)
    confidence = divide(abs(pilot)**2, ((abs(tx)**2) * HANN[None,:,None]).sum(axis=1) / HANN.sum())
    return orientation, confidence


def by_group(q, weights):
    weighted = [divide((q[..., ix] * weights[..., ix]).sum(axis=-1), weights[...,ix].sum(axis=-1))
                for ix in (CORE, GUARD)]
    return np.column_stack([item for split in weighted for item in (split.mean(axis=1), split.min(axis=1))])


def phase_features(windows):
    x = np.asarray(windows, dtype=np.complex128)
    if x.ndim != 3 or x.shape[1:] != (2*HALF, 17):
        raise ValueError("Expected complete real 64 by 17 windows")
    a, w1 = moment(x[:, :HALF], x[:, HALF:], 0, HALF)
    b, w2 = moment(x[:, HALF:], x[:, :HALF], HALF, 0)
    q = np.stack((a, b), axis=1)
    weights = np.stack((w1, w2), axis=1)
    return by_group(q.real, weights), by_group(q.imag, weights)


def measurement(windows):
    real, right = phase_features(windows)
    x = np.column_stack((ORIGINAL(windows), real, right))
    if not np.isfinite(x).all() or np.any(abs(x[:, SOURCE_WIDTH:]) > 1+1e-12):
        raise ValueError("Invalid normalized residual orientation")
    return x


def shuffle(new, score, old_ok):
    observed = np.isfinite(new).all(axis=1)
    layers = 2*np.floor(score/.25).astype(int) + old_ok
    rng = np.random.default_rng(62011)
    actual = np.zeros_like(new)
    moved = actual.copy()
    keep = np.zeros(len(new), bool)
    gaps = []
    for layer in np.unique(layers[observed]):
        rows = np.flatnonzero(observed & (layers == layer))
        if len(rows) <= 1:
            continue
        rows = rng.permutation(rows)
        donor = np.roll(rows, 1)
        actual[rows] = new[rows]
        moved[rows] = new[donor]
        keep[rows] = True
        gaps.extend(abs(score[rows] - score[donor]))
    if any(d >= .25 for d in gaps):
        raise ValueError("Score-matched swap left the allowed stratum")
    return actual, moved, keep, observed, gaps


def check_measure():
    t = np.arange(64)
    wave = np.exp(2j*np.pi*15*t/BINS)
    carrier = wave[None,:,None]*np.exp(.13j*np.arange(17))[None,None,:]
    size = .25*np.sin(2*np.pi*t/8)[None,:,None]
    amplitude = carrier*(1+size)
    quadrature = carrier*(1+1j*size)
    real, off = phase_features(amplitude)
    np.testing.assert_allclose(real, 1., atol=.004)
    np.testing.assert_allclose(off, 0., atol=.085)
    real_phase, wrong_phase = phase_features(quadrature)
    np.testing.assert_allclose(real_phase, -1., atol=.004)
    np.testing.assert_allclose(wrong_phase, 0., atol=.085)
    for transform in ((3+4j)*amplitude, amplitude*np.exp(2j*np.pi*4*t/BINS)[None,:,None]):
        transformed = phase_features(transform)
        np.testing.assert_allclose(transformed[0], real, atol=1e-12)
        np.testing.assert_allclose(transformed[1], off, atol=1e-12)
    trial = np.arange(24, dtype=float).reshape(6, 4)
    old = np.array([True, True, False, True, True, True])
    actual, moved, keep, _, _ = shuffle(trial, np.array([.02,.07,.12,.3,.31,.7]), old)
    np.testing.assert_array_equal(keep, [True,True,False,True,True,False])
    np.testing.assert_array_equal(np.sort(actual[keep], axis=0), np.sort(moved[keep], axis=0))
    np.testing.assert_array_equal(moved[~keep], 0.)


def run(project, data, output):
    signed.check()
    signed.prior.check()
    check_measure()
    observations = {}
    design_cache = {}

    def capture(wave, scores, old_ok):
        clear, wrong = wave[:,SOURCE_WIDTH:SOURCE_WIDTH+4], wave[:,SOURCE_WIDTH+4:]
        if clear.shape[1:] != (4,) or wrong.shape[1:] != (4,):
            raise ValueError("Read frame lacked prelocked phase axes")
        real, moved, keep, observed, gaps = shuffle(clear, scores, old_ok)
        name = MEASUREMENT_ORDER[len(observations)]
        if design_cache:
            raise ValueError("Previous frame designs did not consume their own readouts")
        design_cache.update({
            "known_physical": np.zeros_like(real),
            "fortyfive_axis": np.where(keep[:,None], wrong, 0.),
            "matched_score_swap": moved,
            "actual_carrier_axes": real,
        })
        observations[name] = dict(
            complete_short=int(observed.sum()), active_new_slots=int(keep.sum()),
            singleton_bins_omitted=int((observed & ~keep).sum()),
            score_gap_max=max(gaps),
            true_median=np.median(real[keep], axis=0).tolist(),
            rotated_median=np.median(wrong[keep], axis=0).tolist(),
        )
        return EXCHANGED(wave[:, :SOURCE_WIDTH], scores, old_ok)

    def features(margin, old, short, old_ok, short_ok, arm):
        extra = design_cache.pop(arm)
        if len(extra) != len(short) or not (extra[~short_ok] == 0).all():
            raise ValueError("A frame was mismatched to its measured support")
        return np.column_stack((
            np.tanh(margin/2), short_ok, old_ok, np.where(old_ok[:,None], old, 0.),
            np.where(short_ok[:,None], short, 0.), extra,
        )).astype(np.float32)

    def already_checked():
        pass

    with patch.multiple(signed, WIDTH=WIDTH, FIT_ARMS=ARMS, GATES=GATES, features=features, check=already_checked):
        with patch.multiple(signed.prior, FEATURES=SOURCE_WIDTH+8, measurement=measurement,
                            exchanged=capture, check=already_checked):
            signed.run(project, data, output, objective="carrier_residual_axes_comparison",
                       protocol=HERE/"PROTOCOL_ZH.md", fit_arms=ARMS)
    if design_cache or tuple(observations) != MEASUREMENT_ORDER:
        raise ValueError("The detector frames changed scope")
    result = output/"results.json"
    saved = signed.shared.json.loads(result.read_bytes())
    saved["carrier_residual_support"] = observations
    saved["phase_feature_fields"] = NAMES
    signed.shared.write(result, saved)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if not args.verify and any((HERE/name).exists() for name in FILES):
        raise FileExistsError("Preserve the original carrier-axis comparison")
    signed.configure_cpu()
    with TemporaryDirectory(prefix="carrier_axes_", dir=HERE) as tmp:
        scratch = Path(tmp)
        run(args.project, args.data, scratch)
        if args.verify:
            checks = {}
            for name in FILES:
                result = (scratch/name).read_bytes()
                if result != (HERE/name).read_bytes():
                    raise ValueError(f"Independent experiment differed in {name}")
                checks[name] = sha256(result).hexdigest()
            signed.shared.write(HERE/"verification.json", dict(byte_exact=checks, formal_confirmation_scored=False))
        else:
            for name in FILES:
                (scratch/name).replace(HERE/name)


if __name__ == "__main__":
    main()
