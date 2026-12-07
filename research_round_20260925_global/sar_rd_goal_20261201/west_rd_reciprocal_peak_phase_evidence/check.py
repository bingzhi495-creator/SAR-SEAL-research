"""Counterexamples for reciprocal peak differences and local-background phase."""

import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
N = 32
FFT = 128
TIME = np.arange(N)


def tone(frequency):
    return np.exp(2j * np.pi * frequency * TIME)


def wrap(value):
    return (value + 0.5) % 1.0 - 0.5


def peak(signal):
    return wrap(np.argmax(np.abs(np.fft.fft(signal * np.hanning(N), FFT)) ** 2) / FFT)


def local_phase_carrier(centre, guard):
    opposite = np.vdot(guard[:-1], guard[1:]).conjugate()
    same = np.vdot(centre[:-1], centre[1:])
    return np.angle(same * opposite) / (2.0 * np.pi)


def summarize(centre_halves, near_halves):
    # Units are natural 32-pulse frequency bins, even though the peak uses a 128-point grid.
    relative = [wrap(peak(centre) - peak(guard)) for centre, guard in zip(centre_halves, near_halves)]
    phase = [local_phase_carrier(centre, guard) for centre, guard in zip(centre_halves, near_halves)]
    return dict(fft_relative_peak_bins=[round(N * value, 9) for value in relative],
                fft_relative_peak_change_bins=round(N * wrap(relative[1] - relative[0]), 9),
                lag_phase_relative_bins=[round(N * value, 9) for value in phase],
                lag_phase_relative_change_bins=round(N * wrap(phase[1] - phase[0]), 9))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    guard = [tone(3 / 128), tone(11 / 128)]
    common_drift_only = summarize(guard, guard)
    stable_offset = summarize([ref * tone(8 / 128) for ref in guard], guard)
    physical_ramp = summarize([guard[0], guard[1] * tone(8 / 128)], guard)
    mixture = [1.05 * tone(-16 / 128) + .95 * tone(16 / 128),
               .95 * tone(-16 / 128) + 1.05 * tone(16 / 128)]
    static_components_switch = summarize(mixture, [tone(0), tone(0)])
    stationary_centre_with_altered_guard = summarize([tone(0), tone(0)], [tone(0), tone(-8 / 128)])
    assert common_drift_only['fft_relative_peak_bins'] == [0, 0]
    assert stable_offset['fft_relative_peak_bins'] == [2, 2]
    assert physical_ramp == stationary_centre_with_altered_guard
    assert static_components_switch['fft_relative_peak_change_bins'] == 8
    assert abs(static_components_switch['lag_phase_relative_change_bins']) < 2
    result = dict(physical_half_pulses=N, fft_grid_points=FFT, new_science_echo_bytes=0,
                  synthetic_only=True, common_drift_only=common_drift_only, stable_offset=stable_offset,
                  physical_centre_change=physical_ramp, stable_centre_guard_change=stationary_centre_with_altered_guard,
                  fixed_frequency_components_switch_peak=static_components_switch)
    text = json.dumps(result, indent=2) + '\n'
    path = HERE / 'synthetic_receipt.json'
    if args.verify:
        assert path.read_text(encoding='utf-8') == text
    else:
        path.write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
