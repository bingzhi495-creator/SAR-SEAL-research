"""Check nested-window geometry and Fourier amplitudes by direct enumeration."""

import json
from xml.etree import ElementTree as ET

import numpy as np

from measure import (DAYS, HERE, SAFE, WIDTHS, measure, raw_paths, sensor_parameters,
                     window_support)


def slow_samples(raw, prm, rr, cc, mid, n):
    geo, prf, spacing, wavelength, rate, first = prm
    k = int(np.floor(cc))
    w = cc - k
    beta = (1. - w) * rate[k] + w * rate[k+1]
    t = np.arange(mid - n // 2, mid + n // 2)
    centered = first - (geo.burst_row + rr) * geo.line_interval
    dt = centered + t / prf
    distance_column = cc - wavelength * beta * dt * dt / (4. * spacing)
    i = np.floor(distance_column).astype(int)
    weight = distance_column - i
    if not geo.valid(geo.pulse(rr), cc) or np.any((i < 0) | (i + 1 >= 512)):
        return None
    if t.min() < 0 or t.max() >= len(raw):
        return None
    window = (1 - weight) * raw[t, i] + weight * raw[t, i + 1]
    phase = np.pi * beta * (dt - (centered + (mid - .5) / prf)) * (
        dt + (centered + (mid - .5) / prf))
    return window * np.exp(-1j * phase)


def direct(x, shift):
    times = np.arange(len(x))
    h = np.sin(np.pi * times / (len(x) - 1.)) ** 2
    phase = -2j * np.pi * np.outer((np.arange(-4, 5) + shift) / 64., times)
    response = np.exp(phase) @ (x * h / np.sqrt(sum(h*h)))
    values = abs(response) ** 2
    p = values / sum(values)
    return np.array([1. + sum(t * np.log(t) for t in p if t > 0) / np.log(9.), p[4]])


def run():
    ledger = {}
    main = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    assert main["formal_confirmation"] == "unscored"
    for day in DAYS:
        files, shapes = raw_paths(day)
        assert shapes == main["dates"][day]["source"]
        keys = list(files)
        sites = 0
        power_checks = 0
        largest = 0.
        for k in np.linspace(0, len(keys) - 1, num=8, dtype=int):
            _, n, vv, vh, header = files[keys[k]]
            metadata = ET.parse(header).getroot()
            ps = tuple(sensor_parameters(metadata, p, n) for p in SAFE)
            raws = tuple(np.load(p, allow_pickle=False, mmap_mode="r") for p in (vv, vh))
            for rr, cc in ((0.25, 0.25), (32.25, 276.25), (254.25, 247.25),
                           (480.25, 301.25), (510.25, 510.25)):
                mid = round(float(ps[-1][0].pulse(rr)) + .5)
                expected, _ = window_support(ps, np.array([mid]), np.array([rr]), np.array([cc]), n)
                for j, width in enumerate(WIDTHS):
                    waves = [slow_samples(a, p, rr, cc, mid, width) for a, p in zip(raws, ps)]
                    assert bool(expected[0, j]) == all(v is not None for v in waves)
                    sites += 1
                    if expected[0, -1]:
                        for a, p, wave in zip(raws, ps, waves):
                            band, _ = measure(a, p, mid, rr, cc)
                            for name, shift in (("real", 0), ("offset", 16)):
                                independent = direct(wave, shift)
                                largest = max(largest, float(np.max(abs(independent - band[name+str(width)]))))
                                power_checks += 1
        assert power_checks > 0 and largest < 1e-10
        assert main["dates"][day]["max_same_frequency_zero_padding_difference"] < 1e-12
        ledger[day] = dict(geometry_site_width_checks=sites, independent_dft_checks=power_checks,
                           maximum_absolute_readout_error=largest)
    (HERE / "verification.json").write_text(json.dumps(ledger, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")


if __name__ == "__main__":
    run()
