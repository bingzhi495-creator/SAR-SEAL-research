"""Verify measured candidate features by scalar interpolation and direct DFT."""

import argparse
import cmath
import json
import math
from pathlib import Path
import sys
from xml.etree import ElementTree

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "matched_complex_observations"))
from blind import DAYS, PATTERN, ROOT, SAFE, sensor_parameters

SAMPLES = 64
TAPS = tuple(range(-32, 33, 8))
ARMS = ("brightness", "doppler", "joint", "shifted_range", "shifted_frequency")
FREQUENCY_BINS = (tuple(range(-4, 5)), tuple(range(12, 21)))
HANN = tuple((1 - math.cos(math.tau * j / (SAMPLES - 1))) / 2 for j in range(SAMPLES))
OSCILLATOR = {
    f: tuple(cmath.exp(-1j * math.tau * f * j / SAMPLES) for j in range(SAMPLES))
    for band in FREQUENCY_BINS for f in band
}


def pull_track(raw, parameters, center, row, column):
    geom, prf, spacing, wavelength, rates, first = parameters
    k = math.floor(column)
    assert 0 <= k < 511 and bool(geom.valid(geom.pulse(row), column))
    rate = float(rates[k]) + (column - k) * float(rates[k + 1] - rates[k])
    azimuth_time = (geom.burst_row + row) * geom.line_interval
    mid = center - 0.5
    center_dt = first + mid / prf - azimuth_time
    quadratic = rate / (2 * prf ** 2)
    linear = center_dt * rate / prf
    migration = wavelength * rate / (4 * spacing)
    result = []
    for pulse in range(center - SAMPLES // 2, center + SAMPLES // 2):
        assert 0 <= pulse < len(raw)
        dt = first + pulse / prf - azimuth_time
        slant_range = column - migration * dt * dt
        low = math.floor(slant_range)
        assert 0 <= low < 511
        left, right = complex(raw[pulse, low]), complex(raw[pulse, low + 1])
        sample = left + (slant_range - low) * (right - left)
        t = pulse - mid
        correction = cmath.exp(-1j * math.tau * (linear * t + quadratic * t * t))
        result.append(sample * correction)
    return result


def power_at(trace, frequency):
    tapered = (v * w for v, w in zip(trace, HANN, strict=True))
    dft = sum(v * h for v, h in zip(tapered, OSCILLATOR[frequency], strict=True))
    return abs(dft) ** 2


def readout(raw, parameters, coordinate, shifted):
    center, row, col = coordinate
    assert int(center) == center
    results = []
    for origin in (float(col), float(col) + shifted):
        traces = [pull_track(raw, parameters, int(center), float(row), origin + tap) for tap in TAPS]
        means = [math.fsum(abs(c) ** 2 for c in trace) / SAMPLES for trace in traces]
        contrast = math.log10((math.fsum(means[3:6]) / 3 + 1e-30) /
                              (math.fsum(means[:3] + means[6:]) / 6 + 1e-30))
        fractions = []
        for band in FREQUENCY_BINS:
            powers = [math.fsum(power_at(trace, f) for trace in traces[3:6]) for f in band]
            fractions.append(math.fsum(powers[3:6]) / max(math.fsum(powers), 1e-30))
        results.append((contrast, *fractions))
    return results


def compose(polarizations):
    vv, vh = polarizations
    light = (vv[0][0], vh[0][0])
    aligned = (vv[0][1], vh[0][1])
    far = (vv[1][0], vh[1][0])
    offset = (vv[0][2], vh[0][2])
    return light + (0, 0), (0, 0) + aligned, light + aligned, far + aligned, light + offset


def load_sample_sources(day, keys):
    vh_parent = ROOT / "later_acquisitions" / day / "private" / "native"
    vv_parent = ROOT / "later_polar_transfer" / "private" / day / "native_vv"
    sources = {}
    for key in set(keys):
        assert key.isdigit()
        vh, = (p for p in vh_parent.glob(f"*-vh-*-VD_{key}_rescaled.npy")
               if PATTERN.fullmatch(p.name) is not None and PATTERN.fullmatch(p.name)[7] == key)
        vv = vv_parent / f"{key}.npy"
        arrays = [np.load(p, mmap_mode="r", allow_pickle=False) for p in (vv, vh)]
        assert arrays[0].shape == arrays[1].shape and arrays[0].shape[1] == 512
        assert all(a.dtype == np.complex64 for a in arrays)
        metadata = ElementTree.parse(vh.with_name(f"DB_OPENSAR_VD_{key}.xml")).getroot()
        parameters = [sensor_parameters(metadata, p, len(arrays[0])) for p in SAFE]
        sources[key] = arrays, parameters
    return sources


def check_day(data, day):
    with np.load(data / HERE.name / f"{day}_audit.npz", allow_pickle=False) as z:
        keys, coords, offsets, expected = (z[m] for m in ("keys", "coords", "offsets", "expected"))
    n = len(keys)
    assert n == len(coords) == len(offsets) == len(expected) == 24
    assert coords.shape == (n, 3) and expected.shape == (n, len(ARMS), 4)
    assert np.isfinite(expected).all() and np.all(np.abs(offsets) == 72)
    sources = load_sample_sources(day, keys)
    independent = []
    for key, xy, shift in zip(keys, coords, offsets, strict=True):
        arrays, parameters = sources[key]
        values = [readout(a, p, xy, int(shift)) for a, p in zip(arrays, parameters, strict=True)]
        independent.append(compose(values))
    independent = np.asarray(independent)
    np.testing.assert_allclose(independent, expected, rtol=0, atol=2e-7)
    error = abs(independent - expected)
    return dict(audited_positions=n, distinct_sample_crops=len(sources),
                negative_shift_positions=int(np.sum(offsets == -72)),
                positive_shift_positions=int(np.sum(offsets == 72)),
                matched_feature_values=int(expected.size),
                directly_interpolated_complex_samples=n * 2 * 2 * len(TAPS) * SAMPLES,
                directly_calculated_dft_coefficients=n * 2 * 2 * 3 * sum(map(len, FREQUENCY_BINS)),
                maximum_absolute_error_by_arm={name: float(error[:, i].max()) for i, name in enumerate(ARMS)},
                maximum_absolute_error=float(error.max()))


def run(data):
    days = {day: check_day(data, day) for day in DAYS}
    result = dict(
        reference_labels_used=False,
        time_samples_per_track=SAMPLES,
        native_tracks_per_range_readout=len(TAPS),
        range_readouts_per_channel=2,
        channel_order=["VV", "VH"],
        direct_transform="Scalar complex interpolation, polynomial phase, explicit Hann, direct DFT",
        maximum_accepted_absolute_feature_error=2e-7,
        audited_positions=sum(r["audited_positions"] for r in days.values()),
        matched_feature_values=sum(r["matched_feature_values"] for r in days.values()),
        directly_interpolated_complex_samples=sum(r["directly_interpolated_complex_samples"] for r in days.values()),
        directly_calculated_dft_coefficients=sum(r["directly_calculated_dft_coefficients"] for r in days.values()),
        maximum_absolute_error=max(r["maximum_absolute_error"] for r in days.values()),
        dates=days,
    )
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (HERE / "feature_verification.json").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    run(parser.parse_args().data)

