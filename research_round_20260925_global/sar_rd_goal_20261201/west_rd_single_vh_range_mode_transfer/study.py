"""Train West VH residual heads on cross-half range-mode transfer."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
spec = spec_from_file_location("west_dpss_common_training", PUBLIC / "west_rd_dpss_residual_transfer/study.py")
prior = module_from_spec(spec)
spec.loader.exec_module(prior)
run_common = prior.run
ARMS = ("common_hann", "second_half_phase_control", "matched_score_swap", "actual_range_mode")
HALF = 32
WINDOW = 64
N_RANGE = 17
MODULATOR = np.exp(2j * np.pi * (np.arange(N_RANGE) ** 2) / 23)
PHYSICS = ("core_transfer_mean", "core_transfer_min", "guard_transfer_mean", "guard_transfer_min")


def covariance(windows):
    norms = np.linalg.norm(windows, axis=2, keepdims=True)
    standardized = np.divide(windows, norms, out=np.zeros_like(windows), where=norms > 0)
    return np.einsum("bhtr,bhts->bhrs", standardized.conj(), standardized, optimize=True)


def projected_transfer(cov):
    _, vectors = np.linalg.eigh(cov)
    lead = vectors[..., -1]
    diag = np.diagonal(cov, axis1=-2, axis2=-1)
    out = cov.copy()
    k = np.arange(cov.shape[-1])
    out[..., k, k] -= diag
    alt = out[:, ::-1]
    denominator = np.linalg.norm(alt, axis=(-2, -1))
    contribution = np.einsum("bhr,bhrs,bhs->bh", lead.conj(), alt, lead, optimize=True).real
    return np.divide(contribution, denominator, out=np.zeros_like(contribution), where=denominator > 0)


def summarize(half_windows):
    features = []
    for ranges in (prior.CORE, prior.SIDES):
        transfers = projected_transfer(covariance(half_windows[..., ranges]))
        features.extend((transfers.mean(axis=1), transfers.min(axis=1)))
    return np.column_stack(features)


def measure(windows):
    values = np.asarray(windows, dtype=np.complex128)
    power = prior.periodogram(values, prior.HANN)
    anchor = np.argmax(power[:, :, prior.CORE].sum(axis=2), axis=1)
    common = prior.features(power, anchor)
    halves = values.reshape(-1, 2, HALF, N_RANGE)
    wrong = halves.copy()
    wrong[:, 1] *= MODULATOR[None, None, :]
    actual = summarize(halves)
    phase_control = summarize(wrong)
    result = np.column_stack((common, phase_control, actual, actual))
    if not np.isfinite(result).all():
        raise ValueError("A measured short-window readout is not finite")
    if np.any(np.abs(result[:, 4:]) > 1. + 1e-12):
        raise ValueError("Normalized residual projection exceeds its bound")
    return result


def design(x, arm):
    common = x[:, :-12]
    if arm == "common_hann":
        delta = np.zeros((len(x), 4), dtype=x.dtype)
    elif arm == "second_half_phase_control":
        delta = x[:, -12:-8]
    elif arm == "actual_range_mode":
        delta = x[:, -8:-4]
    elif arm == "matched_score_swap":
        delta = x[:, -4:]
    else:
        raise ValueError(arm)
    return np.column_stack((common, delta))


def check_measurement():
    coherent = np.exp(2j * np.pi * 7 * np.arange(WINDOW) / WINDOW)
    z = np.broadcast_to(coherent[None, :, None], (1, WINDOW, N_RANGE)).copy()
    x = z.reshape(1, 2, HALF, N_RANGE)
    signal = summarize(x)
    np.testing.assert_allclose(signal, [[np.sqrt(2/3)]*2 + [np.sqrt(9/10)]*2], atol=1e-14)
    np.testing.assert_allclose(summarize(x[:, ::-1]), signal, atol=1e-14)
    np.testing.assert_allclose(summarize(x * (3+2j)), signal, atol=1e-14)

    rng = np.random.default_rng(94614)
    noise = rng.normal(size=(3, 2, HALF, N_RANGE)) + 1j*rng.normal(size=(3, 2, HALF, N_RANGE))
    selection = np.concatenate((x, noise), axis=0)
    offset = selection.copy()
    offset[:, 1] *= MODULATOR[None, None, :]
    np.testing.assert_allclose(abs(offset), abs(selection), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(abs(np.fft.fft(offset, axis=2)), abs(np.fft.fft(selection, axis=2)),
                               rtol=1e-14, atol=1e-14)
    for ranges in (prior.CORE, prior.SIDES):
        before = covariance(selection[..., ranges])
        after = covariance(offset[..., ranges])
        np.testing.assert_allclose(np.linalg.eigvalsh(before), np.linalg.eigvalsh(after), atol=1e-14)
        np.testing.assert_allclose(np.trace(before, axis1=-1, axis2=-2), len(ranges), atol=1e-14)
    weak = summarize(offset[:1])
    assert (weak < signal - .05).all()
    single = noise[:1].copy()
    single[..., 1:] = 0.
    np.testing.assert_array_equal(summarize(single), np.zeros((1, 4)))

    trial = np.arange(80, dtype=float).reshape(5, 16)
    traded, receipt = prior.swap(trial, np.array([.01, .08, .12, .24, .27]))
    assert receipt["usable"] == receipt["changed"] == 4
    np.testing.assert_array_equal(traded[:4, :-4], trial[:4, :-4])
    np.testing.assert_array_equal(np.sort(traded[:4, -4:], axis=0), np.sort(trial[:4, -4:], axis=0))
    assert not np.isfinite(traded[-1]).any()


def run(project, data, output):
    with patch.multiple(prior, ARMS=ARMS, measure=measure, design=design, check_measurement=check_measurement):
        run_common(project, data, output)
    result_path = output / "results.json"
    result = prior.shared.json.loads(result_path.read_bytes())
    result["single_vh_range_mode_measurement"] = dict(
        feature_order=PHYSICS,
        half_pulses=HALF,
        range_bins=N_RANGE,
        same_window_phase_control_preserves_pulse_sample_power=True,
        same_window_phase_control_preserves_per_track_half_spectrum=True,
        same_window_phase_control_preserves_covariance_eigenvalues=True,
        phase_constant_formula="exp(2j*pi*j**2/23) applied only to second half",
        formal_confirmation_scored=False,
    )
    prior.shared.write(result_path, result)


if __name__ == "__main__":
    with patch.multiple(prior.shared, HERE=HERE, run=run):
        prior.shared.main()
