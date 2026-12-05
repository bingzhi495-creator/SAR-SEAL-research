"""Test whether same-window DPSS changes add transferable RD ranking evidence."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.signal.windows import dpss


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
spec = spec_from_file_location("west_waveform_300", PUBLIC / "west_rd_lag_phase_closure/study.py")
shared = module_from_spec(spec)
spec.loader.exec_module(shared)
original_run = shared.run
original_reader = shared.read_observations
original_report = shared.recalibrate.study


ARMS = ("hann_only", "bandwidth_control", "dpss_swapped", "dpss_same_window")
N = 64
FEATURES = 16
CORE = np.r_[7:10]
SIDES = np.r_[0:5, 12:17]
SCORE_BIN = .25
SEED = 63971
SHIFT = .548577
HANN = np.hanning(N)
DPSS = dpss(N, 1.5, Kmax=2)
MODULATE = np.exp(2j*np.pi*SHIFT*np.arange(N)/N)
DOUBLE_HANN = np.array([HANN * MODULATE, HANN * MODULATE.conj()])


def periodogram(values, taper):
    z = np.fft.fft(values * taper[None, :, None], axis=1)
    return abs(z)**2 / np.vdot(taper, taper).real


def band(power, anchor, halfwidth):
    bins = (anchor[:, None] + np.arange(-halfwidth, halfwidth+1)) % N
    return np.take_along_axis(power, bins[:, :, None], axis=1).sum(axis=1)


def features(power, anchor):
    broad = band(power, anchor, 2)
    inner = band(power, anchor, 1)
    numerator = inner[:, CORE].sum(axis=1)
    denominator = power[:, :, CORE].sum(axis=(1, 2))
    center_fraction = numerator / denominator
    side_fraction = inner[:, SIDES].sum(axis=1) / power[:, :, SIDES].sum(axis=(1, 2))
    center = broad[:, CORE].mean(axis=1)
    background = broad[:, SIDES].mean(axis=1)
    contrast = np.tanh((np.log(center + 1.e-30) - np.log(background + 1.e-30)) / 4.)
    single_track = np.divide(broad[:, 8], 3 * center, out=np.zeros_like(center), where=center > 0)
    return np.column_stack((contrast, center_fraction, center_fraction - side_fraction, single_track))


def measure(windows):
    values = np.asarray(windows, dtype=np.complex128)
    hann_power = periodogram(values, HANN)
    anchor = np.argmax(hann_power[:, :, CORE].sum(axis=2), axis=1)
    taper = np.mean([periodogram(values, t) for t in DPSS], axis=0)
    control = np.mean([periodogram(values, t) for t in DOUBLE_HANN], axis=0)
    common = features(hann_power, anchor)
    true = features(taper, anchor) - common
    nuisance = features(control, anchor) - common
    result = np.column_stack((common, nuisance, true, true))
    if not np.isfinite(result).all():
        raise ValueError("A short waveform lacks a finite center/guard readout.")
    return result


def swap(values, scores):
    result = values.copy()
    measured = np.isfinite(values).all(axis=1)
    bins = np.floor(scores / SCORE_BIN).astype(int)
    rng = np.random.default_rng(SEED)
    gaps = []
    for k in np.unique(bins[measured]):
        ids = np.flatnonzero(measured & (bins == k))
        if len(ids) == 1:
            result[ids] = np.nan
            continue
        ordered = rng.permutation(ids)
        donors = np.roll(ordered, 1)
        result[ordered, -4:] = values[donors, -4:]
        gaps.extend(abs(scores[ordered] - scores[donors]))
    if any(gap >= SCORE_BIN for gap in gaps):
        raise ValueError("The paired score window was crossed.")
    changed = np.isfinite(result).all(axis=1) & np.any(result[:, -8:-4] != result[:, -4:], axis=1)
    receipt = dict(measured=int(measured.sum()), usable=len(gaps), changed=int(changed.sum()),
                   donor_score_gap_median=float(np.median(gaps)) if gaps else None,
                   donor_score_gap_max=float(np.max(gaps)) if gaps else None)
    return result, receipt


def check_measurement():
    t = np.arange(N)
    signal = np.exp(2j*np.pi*7*t/N)
    z = np.broadcast_to(signal[None, :, None], (1, N, 17)).copy()
    stable = measure(z)
    np.testing.assert_allclose(stable[0, [0, 2]], 0., atol=1e-14)
    np.testing.assert_allclose(stable[0, 3], 1/3, atol=1e-14)
    np.testing.assert_allclose(measure(z * (3 + 2j)), stable, atol=1e-14)
    z *= np.exp(2j*np.pi*13*t/N)[None, :, None]
    np.testing.assert_allclose(measure(z), stable, atol=1e-14)
    for window in (HANN, *DPSS, *DOUBLE_HANN):
        v = periodogram(z, window)
        np.testing.assert_allclose(v.sum(axis=1), N, atol=1e-10)
    vals = np.tile(np.arange(FEATURES), (5, 1)).astype(float) + np.arange(5)[:, None]
    exchanged, receipt = swap(vals, np.array([0.01, 0.08, 0.12, 0.24, 0.27]))
    assert receipt["usable"] == receipt["changed"] == 4
    np.testing.assert_array_equal(exchanged[:4, :-4], vals[:4, :-4])
    np.testing.assert_array_equal(np.sort(exchanged[:4, -4:], axis=0), np.sort(vals[:4, -4:], axis=0))
    assert not np.isfinite(exchanged[-1]).any()


def design(x, arm):
    common = x[:, :-12]
    if arm == "hann_only":
        delta = np.zeros((len(x), 4), dtype=x.dtype)
    elif arm == "bandwidth_control":
        delta = x[:, -12:-8]
    elif arm == "dpss_same_window":
        delta = x[:, -8:-4]
    else:
        delta = x[:, -4:]
    return np.column_stack((common, delta))


def run(project, data, output):
    swaps = {}

    def observations(r, project, data, day, calls):
        raw = original_reader(r, project, data, day, calls)
        corrected, counts = swap(raw, calls[:, 0])
        scope = "train" if len(swaps) < 2 else "full"
        key = f"{day}_{scope}"
        assert key not in swaps
        swaps[key] = counts
        return corrected

    def report(r, cfar, early, late, threshold, support, training, destination, **kwargs):
        assert len(swaps) == 4
        training["early_spectral_swap"] = swaps.copy()
        return original_report(r, cfar, early, late, threshold, support, training, destination, **kwargs)

    with patch.multiple(shared, ARMS=ARMS, NEW_FEATURES=FEATURES, measure=measure,
                        read_observations=observations, check_measurement=check_measurement, design=design):
        with patch.object(shared.recalibrate, "study", report):
            original_run(project, data, output)
    report_file = output / "results.json"
    result = shared.json.loads(report_file.read_bytes())
    result["measured_matched_score_swap"] = swaps
    shared.write(report_file, result)


if __name__ == "__main__":
    with patch.multiple(shared, HERE=HERE, run=run):
        shared.main()
