"""Synthetic checks for fractional Doppler and phase-aware trajectory readout."""
import numpy as np

from fractional import coherent_power, continuous_power, dense_profiles


def test_fractional_tone():
    n = 64
    time = np.arange(n) / 7500.
    taper = np.hanning(n)
    frequencies = np.array([6., 6.5, -6.5]) * 7500. / n
    delay = np.array([1.25])
    profiles = np.exp(2j * np.pi * frequencies[1] * time[:, None]) * np.sqrt([[1., 4., 9.]])
    exact = continuous_power(profiles, taper, time, np.array([[frequencies[1]]]), delay)
    expected = (.75 * 4 + .25 * 9) * taper.sum() ** 2 / n
    np.testing.assert_allclose(exact, expected, rtol=1e-12)
    exact_bin = continuous_power(profiles, taper, time, frequencies[:1, None], delay)
    index = n // 2 + 6
    grid = np.fft.fftshift(np.fft.fft(profiles * taper[:, None], axis=0, norm="ortho"), axes=0)
    np.testing.assert_allclose(exact_bin, .75 * abs(grid[index, 1]) ** 2 + .25 * abs(grid[index, 2]) ** 2)
    opposite = continuous_power(profiles, taper, time, frequencies[2:, None], delay)
    assert (exact > 1.3 * exact_bin).all() and (opposite < exact * 1e-4).all()


def test_phase_and_distance():
    m, n = 256, 64
    df, start = 250000., 9.6e9
    raw_freq = start + np.arange(m) * df
    time = np.arange(n) / 7500.
    true_delay = (18.13 + np.linspace(-.2, .2, n)) / (m * df)
    pvp = dict(SC0=np.full(n, start), SCSS=np.full(n, df), FX1=np.full(n, start),
               FX2=np.full(n, raw_freq[-1]))
    aq = dict(analyzed_frequency_samples=m, fx_sample_spacing_hz=df)
    for sign in (1, -1):
        raw = np.exp(sign * 2j * np.pi * true_delay[:, None] * raw_freq)
        profile, axis, center = dense_profiles(sign, raw, pvp, aq)
        scaled_delay = (true_delay[None] - axis[0]) / (axis[1] - axis[0])
        phase = sign * 2 * np.pi * center * true_delay[None]
        shifts = 2 * np.pi * (7500. / n) * 16 * time[None]
        powers = coherent_power(profile, np.hanning(n), scaled_delay,
                                np.stack([phase, -phase, phase + shifts]))
        expected = (np.hanning(m).sum() * np.hanning(n).sum()) ** 2 / (m * n)
        assert abs(powers[0, 0] / expected - 1.) < .03
        assert (powers[1:, 0] < .002 * powers[0, 0]).all()


if __name__ == "__main__":
    test_fractional_tone()
    test_phase_and_distance()
    print("Synthetic fractional Doppler and trajectory checks passed")

