"""Calculate matched-support responses with and without physical phase tracking."""
import numpy as np


def interpolate(signal, columns):
    columns = np.asarray(columns)
    lo = np.floor(columns).astype(np.int64)
    if np.min(lo) < 0 or np.max(lo) + 1 >= signal.shape[1]:
        raise ValueError("Range interpolation exceeded the common measured window")
    row = np.arange(len(signal))[:, None]
    v = columns - lo
    return (1. - v) * signal[row, lo] + v * signal[row, lo + 1]


def powers(signal, columns, freq, times, column_mid, freq_mid):
    times = np.asarray(times)
    freq_mid = np.asarray(freq_mid)
    constant_phase = (times - (times[0] + times[-1]) / 2.)[:, None] * freq_mid
    phi_step = .5 * (freq[1:] + freq[:-1]) * np.diff(times)[:, None]
    full_phase = np.concatenate((np.zeros_like(freq[:1]), np.cumsum(phi_step, axis=0)))
    tracked = interpolate(signal, columns)
    fixed = interpolate(signal, np.broadcast_to(column_mid, columns.shape))
    window = np.hanning(len(signal))[:, None]
    window /= window.sum()

    def response(samples, phase):
        return np.abs(np.sum(window * samples * np.exp(-2j * np.pi * phase), axis=0))**2

    return dict(signed_center=response(fixed, constant_phase),
                opposite_center=response(fixed, -constant_phase),
                range_only=response(tracked, constant_phase),
                signed_tracked=response(tracked, full_phase),
                opposite_tracked=response(tracked, -full_phase))
