"""Check a simplified, one-range-cell spectral bridge without radar data."""

import json

import numpy as np


def check_bridge():
    rng = np.random.default_rng(20261130)
    sample_count = 64
    bins = np.fft.fftfreq(sample_count)
    measured_spectrum = rng.normal(size=sample_count) + 1j * rng.normal(size=sample_count)
    phase_filter = np.exp(1j * 13 * bins**2)

    focused = np.fft.ifft(phase_filter * measured_spectrum, norm="ortho")
    spectral_error = np.max(np.abs(np.abs(np.fft.fft(focused, norm="ortho")) - np.abs(measured_spectrum)))

    bandwidth_window = np.clip(1 - (np.abs(bins) / 0.40) ** 2, 0, 1)
    retained = bandwidth_window >= 0.25
    windowed = np.fft.ifft(phase_filter * bandwidth_window * measured_spectrum, norm="ortho")
    rescaled = np.fft.fft(windowed, norm="ortho")[retained] / bandwidth_window[retained]
    passband_error = np.max(np.abs(np.abs(rescaled) - np.abs(measured_spectrum[retained])))

    second_spectrum = measured_spectrum.copy()
    second_spectrum[bandwidth_window == 0] += 10j
    second_windowed = np.fft.ifft(phase_filter * bandwidth_window * second_spectrum, norm="ortho")

    # Two distinct complex apertures with identical detected image amplitudes.
    first_image = np.ones(sample_count)
    shifted_image = np.exp(2j * np.pi * 9 * np.arange(sample_count) / sample_count)
    phase_example_peaks = [int(np.argmax(np.abs(np.fft.fft(image)))) for image in (first_image, shifted_image)]

    assert spectral_error < 1e-12 and passband_error < 1e-12
    assert np.array_equal(windowed, second_windowed)
    np.testing.assert_allclose(np.abs(first_image), np.abs(shifted_image), atol=1e-14, rtol=0)
    assert phase_example_peaks == [0, 9]

    return {
        "status": "SYNTHETIC_NUMERICAL_CHECK_ONLY",
        "numpy_version": np.__version__,
        "azimuth_bins": sample_count,
        "phase_only_max_amplitude_error": float(spectral_error),
        "retained_bins_with_window_ge_0_25": int(np.sum(retained)),
        "corrected_retained_max_amplitude_error": float(passband_error),
        "discarded_zero_weight_bins": int(np.sum(bandwidth_window == 0)),
        "different_discarded_content_gives_equal_focused_arrays": True,
        "equal_image_amplitude_distinct_spectrum_peak_bins": phase_example_peaks,
    }


if __name__ == "__main__":
    print(json.dumps(check_bridge(), indent=2))
