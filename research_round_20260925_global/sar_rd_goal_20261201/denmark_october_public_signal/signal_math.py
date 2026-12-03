"""Valid linear range matching and centered Doppler reads."""

import numpy as np
from scipy.signal import fftconvolve

C_M_S = 299792458.
SAMPLE_REFERENCE_HZ = 37.53472224e6


def chirp(packet):
    if packet["range_decimation"] != 9:
        raise ValueError("The fixed IW3 route expects ESA range decimation code 9")
    fs = 4 * SAMPLE_REFERENCE_HZ * (5 / 16)
    length = round(fs * packet["tx_pulse_length"])
    t = np.arange(length, dtype=float) / fs
    phase = packet["tx_pulse_start_freq"] * t + .5 * packet["tx_ramp_rate"] * t**2
    return fs, np.exp(2j * np.pi * phase) / np.sqrt(length)


def matched(raw, ref):
    if raw.ndim != 2 or ref.ndim != 1 or raw.shape[1] < len(ref):
        raise ValueError("Expected a complete waveform in each measured pulse")
    return fftconvolve(raw.astype(np.complex128, copy=False),
                      ref[::-1].conj()[None, :], axes=1, mode="valid")


def doppler(rc, taper):
    return np.fft.fftshift(np.fft.fft(rc * taper[:, None], axis=0, norm="ortho"), axes=0)


def verify(raw, ref, rc, taper, rd):
    rng = np.random.default_rng(20241026)
    addresses = [(0, 0), (63, rc.shape[1] - 1)] + list(zip(
        rng.integers(0, raw.shape[0], 40), rng.integers(0, rc.shape[1], 40), strict=True))
    time_error = max(abs(rc[i, j] - np.vdot(ref, raw[i, j:j + len(ref)]))
                     for i, j in addresses) / np.max(abs(rc))
    rows = np.arange(len(rc))
    fft_error = 0.
    tapered = rc * taper[:, None]
    z = rc.shape[0]
    for k, j in addresses:
        weights = np.exp(-2j * np.pi * (k - z // 2) * rows / z)
        direct = np.dot(weights, tapered[:, j]) / np.sqrt(z)
        fft_error = max(fft_error, abs(rd[k, j] - direct))
    fft_error /= np.max(abs(rd))
    delta = abs(np.linalg.norm(tapered)**2 - np.linalg.norm(rd)**2) / np.linalg.norm(tapered)**2
    quarter = doppler(rc * ((1j)**rows)[:, None], taper)
    control_error = np.max(abs(quarter - np.roll(rd, z // 4, axis=0))) / np.max(abs(rd))
    if max(time_error, fft_error, delta, control_error) > 2.e-12:
        raise ValueError(f"Range/DFT/Parseval/quarter-shift errors: "
                         f"{time_error:g}, {fft_error:g}, {delta:g}, {control_error:g}")
    return {"direct_range_checks": len(addresses), "direct_dft_checks": len(addresses),
            "range_relative_to_global_peak": float(time_error),
            "dft_relative_to_global_peak": float(fft_error), "parseval_relative_error": float(delta),
            "quarter_prf_roll_relative_error": float(control_error)}
