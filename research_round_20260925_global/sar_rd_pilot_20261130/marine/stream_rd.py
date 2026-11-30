"""Generate one single-TX/single-RX RD from the public STREAM FMCW data slice."""

import argparse
import json
from pathlib import Path

import numpy as np


LIGHT_SPEED = 299_792_458.0
RANGE_NFFT = 2048
TX_COUNT = 4
TX_INDEX = 1


def range_doppler(adc):
    centered = adc - adc.mean(axis=1, keepdims=True)
    range_profiles = np.fft.rfft(centered * np.hanning(adc.shape[1]), n=RANGE_NFFT, axis=1)
    slow_time = range_profiles * np.hanning(adc.shape[0])[:, None]
    return np.fft.fftshift(np.fft.fft(slow_time, axis=0), axes=0), slow_time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()

    with np.load(args.source) as dataset:
        raw = dataset["samples"]
        if raw.shape != (128, 2048) or dataset["IsMimoMode"].item() != 1:
            raise ValueError("Expected the first 128 chirps from the four-TX STREAM file")
        if not np.array_equal(raw[:, 0], np.arange(1, 129)):
            raise ValueError("Expected a complete sequence of chirp counters in column 0")
        sample_hz = dataset["fs"].item()
        slope_hz_s = dataset["kf"].item()
        same_tx_interval_s = dataset["TInt"].item()
        centre_hz = (dataset["fStrt"].item() + dataset["fStop"].item()) / 2
        time_deltas_ms = np.diff(dataset["block_timestamps"].astype(np.int64)).tolist()

    # A fixed TX avoids slow-time phase steps from mixing the four TDM emitters.
    # Column 0 is a hardware chirp counter, as verified above.
    adc = raw[TX_INDEX::TX_COUNT, 1:].astype(np.float64)
    rd, slow_time = range_doppler(adc)
    sample_count = adc.shape[0]
    power = np.abs(rd) ** 2
    ranges = np.fft.rfftfreq(RANGE_NFFT, d=1 / sample_hz) * LIGHT_SPEED / (2 * slope_hz_s)
    doppler = np.fft.fftshift(np.fft.fftfreq(sample_count, d=same_tx_interval_s))
    speeds = doppler * LIGHT_SPEED / (2 * centre_hz)

    maximum = np.unravel_index(power.argmax(), power.shape)
    eligible = (ranges >= 1)[None, :] & (doppler != 0)[:, None]
    off_zero_maximum = np.unravel_index(np.where(eligible, power, -np.inf).argmax(), power.shape)
    doppler_index, range_index = off_zero_maximum
    doppler_bin = doppler_index - sample_count // 2
    direct = (np.exp(-2j * np.pi * doppler_bin * np.arange(sample_count) / sample_count)
              @ slow_time[:, range_index])
    transform_relative_error = float(abs(direct - rd[off_zero_maximum]) / abs(rd[off_zero_maximum]))
    np.testing.assert_allclose(direct, rd[off_zero_maximum], rtol=1e-12)

    # A real beat tone with a known slow-time phase step verifies both FFT axes.
    injected = np.cos(2 * np.pi * (137 * np.arange(adc.shape[1])[None, :] / RANGE_NFFT
                                  + 5 * np.arange(sample_count)[:, None] / sample_count))
    injected_rd, _ = range_doppler(injected)
    assert np.unravel_index(np.abs(injected_rd).argmax(), injected_rd.shape) == (21, 137)

    record = {
        "source": "https://zenodo.org/records/14215115",
        "file": "GM2_Lab_240522_160943.h5",
        "rx": "Chn1",
        "physical_chirp_rows": [0, 128],
        "fixed_tx_cycle_position_zero_based": TX_INDEX,
        "raw_shape": list(raw.shape),
        "raw_nonzero_sample_count_including_counter": int(np.count_nonzero(raw)),
        "block_timestamp_deltas_ms": time_deltas_ms,
        "processed_chirps": sample_count,
        "samples_per_chirp_excluding_counter": adc.shape[1],
        "adc_sampling_hz": sample_hz,
        "chirp_slope_hz_per_s": slope_hz_s,
        "centre_frequency_hz": centre_hz,
        "same_tx_interval_s": same_tx_interval_s,
        "rd_shape_doppler_by_range": list(rd.shape),
        "nominal_range_bin_spacing_m": float(ranges[1]),
        "doppler_bin_spacing_hz": float(doppler[1] - doppler[0]),
        "radial_velocity_bin_spacing_m_per_s": float(speeds[1] - speeds[0]),
        "velocity_axis_note": "Sensor-relative convention v=lambda*fD/2; approaching/receding sign unverified",
        "strongest_bin": {
            "range_m": float(ranges[maximum[1]]),
            "doppler_hz": float(doppler[maximum[0]]),
            "velocity_m_per_s": float(speeds[maximum[0]]),
        },
        "strongest_nonzero_doppler_bin_at_or_above_1m": {
            "range_m": float(ranges[range_index]),
            "doppler_hz": float(doppler[doppler_index]),
            "velocity_m_per_s": float(speeds[doppler_index]),
            "relative_power_db": float(10 * np.log10(power[off_zero_maximum] / power[maximum])),
        },
        "direct_dft_relative_error_at_checked_nonzero_doppler_bin": transform_relative_error,
        "injected_tone_peak_verified": True,
        "scope": "One contiguous raw slice; no SAR match, target identities, compensation or detector scores",
    }
    args.summary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
    display = 10 * np.log10(np.maximum(power / power.max(), 1e-10))
    mesh = axis.pcolormesh(ranges, speeds, display, shading="nearest", cmap="magma", vmin=-90, vmax=0)
    axis.set(xlim=(0, 45), xlabel="Nominal slant range (m)",
             ylabel="Sensor-relative radial velocity (m/s)",
             title="STREAM Gosport Marina | Public measured FMCW echoes")
    figure.colorbar(mesh, ax=axis, label="Relative power (dB)")
    figure.savefig(args.figure, dpi=180)
    plt.close(figure)
    print(json.dumps(record))


if __name__ == "__main__":
    main()
