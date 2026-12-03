"""Sample one measured CPHD aperture using RD and delay/phase matched filters."""
import numpy as np


def continuous_power(profiles, taper, time, frequencies, range_index):
    """Keep range interpolation in power, as in the original RD baseline."""
    lower = np.floor(range_index).astype(int)
    column = lower.clip(0, profiles.shape[1] - 2)
    fraction = range_index - lower
    pulses = profiles[:, column].T
    trailing = profiles[:, column + 1].T
    wave = np.exp(-2j * np.pi * frequencies[..., None] * time) * taper
    left = np.einsum("api,pi->ap", wave, pulses)
    right = np.einsum("api,pi->ap", wave, trailing)
    return ((1. - fraction) * abs(left) ** 2 + fraction * abs(right) ** 2) / len(time)


def dense_profiles(sign, raw, pvp, audit):
    """Use a common FX band and center its baseband before complex interpolation."""
    m = audit["analyzed_frequency_samples"]
    df = audit["fx_sample_spacing_hz"]
    starts = pvp["SC0"]
    spacing = pvp["SCSS"]
    if np.max(abs(spacing - df)) / df > 1e-11:
        raise ValueError("This dense CPHD implementation requires common FX spacing")
    low = np.max(np.maximum(starts, pvp["FX1"]))
    base = np.maximum(np.ceil((low - starts) / spacing - 1e-10).astype(int), 0)
    fx0 = starts + base * spacing
    center = float(np.median(fx0) + (m - 1) * df / 2)
    band = np.take_along_axis(raw, base[:, None] + np.arange(m), axis=1) * np.hanning(m)
    size = 4 * m
    transform = np.fft.fft if sign == 1 else np.fft.ifft
    profile = np.fft.fftshift(transform(band, n=size, axis=1, norm="ortho"), axes=1) * 2
    delay = np.fft.fftshift(np.fft.fftfreq(size, df))
    profile *= np.exp(sign * 2j * np.pi * (center - fx0[:, None]) * delay)
    return profile, delay, center


def coherent_power(profiles, taper, range_index, phases):
    """Read each vector at its trajectory delay and cancel its expected phase."""
    lower = np.floor(range_index).astype(int)
    column = lower.clip(0, profiles.shape[1] - 2)
    fraction = range_index - lower
    pulse = np.arange(len(taper))
    amp = (1. - fraction) * profiles[pulse, column] + fraction * profiles[pulse, column + 1]
    wave = np.exp(-1j * phases)
    return abs(np.einsum("api,pi->ap", wave, amp * taper)) ** 2 / len(taper)


def sample_points(points, pvp, spectrum, dense, sign, light_speed, baseline_interpolate, shift_bins):
    from time import perf_counter

    stamp = pvp["TxTime"]
    centered = stamp - stamp.mean()
    scaled = centered / np.dot(centered, centered)
    time = stamp - stamp[0]
    taper = np.hanning(len(time))
    tx, rx, srp = (pvp[k] for k in ("TxPos", "RcvPos", "SRPPos"))
    ref = np.linalg.norm(tx - srp, axis=1) + np.linalg.norm(rx - srp, axis=1)
    dense_profile, dense_delay, dense_center = dense
    delay = 2 * spectrum["relative_range_m"] / light_speed
    frequencies = spectrum["doppler_hz"]
    offset = shift_bins * (frequencies[1] - frequencies[0])
    raw = spectrum["power"]
    shifted = np.roll(raw, -shift_bins, axis=0)
    profile = spectrum["range_compressed"]
    carrier = spectrum["centered_carrier_hz"]
    power = np.full((9, len(points)), np.nan, dtype="f4")
    start = perf_counter()
    for first in range(0, len(points), 512):
        sl = slice(first, first + 512)
        local = points[sl, None]
        tau = (np.linalg.norm(tx - local, axis=2)
               + np.linalg.norm(rx - local, axis=2) - ref) / light_speed
        mean = tau.mean(axis=1)
        frequency = sign * carrier * (tau @ scaled)
        power[0, sl] = baseline_interpolate(raw, frequency, mean, frequencies, delay)
        power[1, sl] = baseline_interpolate(raw, -frequency, mean, frequencies, delay)
        power[2, sl] = baseline_interpolate(shifted, frequency, mean, frequencies, delay)
        range_index = (mean - delay[0]) / (delay[1] - delay[0])
        valid = (range_index >= 0) & (range_index < len(delay) - 1)
        queries = np.stack((frequency, -frequency, frequency + offset))
        values = continuous_power(profile, taper, time, queries, range_index)
        power[3:6, sl] = np.where(valid, values, np.nan)
        coherent_index = (tau - dense_delay[0]) / (dense_delay[1] - dense_delay[0])
        valid &= np.all((tau >= delay[0]) & (tau <= delay[-1]), axis=1)
        phase = sign * 2 * np.pi * dense_center * (tau - mean[:, None])
        phase_queries = np.stack((phase, -phase, phase + 2 * np.pi * offset * time))
        values = coherent_power(dense_profile, taper, coherent_index, phase_queries)
        power[6:, sl] = np.where(valid, values, np.nan)
    print(f"Nine-arm sampling finished in {perf_counter() - start:.1f} s", flush=True)
    return power

