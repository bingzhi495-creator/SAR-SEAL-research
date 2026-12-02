"""Replicate the four disjoint measurements with explicit sampled Fourier sums."""

from importlib.util import module_from_spec, spec_from_file_location
import json
from statistics import median
from xml.etree import ElementTree as ET

import numpy as np

from extract import FLAT, HERE, extract
from measure import DAYS, SAFE, raw_paths, sensor_parameters

OLD = HERE.parent / "west_nested_rd_observability"
spec = spec_from_file_location("independent_west_slow_samples", OLD / "verify.py")
earlier = module_from_spec(spec)
spec.loader.exec_module(earlier)


def direct_readout(signal, shift):
    pulses = np.arange(len(signal))
    taper = np.sin(np.pi * pulses / (len(pulses)-1)) ** 2
    omega = (np.arange(-4, 5) + shift) / 64.
    phase_matrix = np.exp(-2j * np.pi * np.outer(omega, pulses))
    response = phase_matrix @ (taper * signal / np.sqrt(taper @ taper))
    power = abs(response) ** 2
    total = float(sum(power))
    return [sum(power[3:6]) / total, power[4] / total]


def direct(trace, shift):
    cuts = (trace[:64], trace[64:128], trace[128:192], trace[192:256])
    views = [direct_readout(v, shift) for v in cuts]
    settings = [direct_readout(trace[96:160], shift), direct_readout(trace, shift)]
    factor = []
    for j in range(2):
        z = sorted(v[j] for v in views)
        factor.append([z[2], z[0], median(z), sum(v > FLAT[j] for v in z)/4.])
    return np.row_stack((settings, np.asarray(factor).T))


def run():
    result = {}
    original = json.loads((HERE/"results.json").read_text(encoding="utf-8"))
    assert original["formal_confirmation"] == "unscored"
    for day in DAYS:
        files, _ = raw_paths(day)
        keys = list(files)
        greatest = 0.
        maximum_power_diff = 0.
        checks = 0
        for k in np.linspace(0, len(keys) - 1, num=8, dtype=int):
            _, n, vv, vh, header = files[keys[k]]
            metadata = ET.parse(header).getroot()
            prm = tuple(sensor_parameters(metadata, p, n) for p in SAFE)
            raws = tuple(np.load(p, allow_pickle=False, mmap_mode="r") for p in (vv, vh))
            for row, col in ((16.25, 113.25), (126.25, 276.25), (254.25, 247.25),
                             (380.25, 301.25), (488.25, 464.25)):
                mid = round(float(prm[-1][0].pulse(row)) + .5)
                for a, p in zip(raws, prm):
                    trace = earlier.slow_samples(a, p, row, col, mid, 256)
                    if trace is None:
                        continue
                    values, power = extract(a, p, mid, row, col)
                    expected = np.stack([direct(trace, s) for s in (0, 16)])
                    greatest = max(greatest, float(np.max(np.abs(expected - values))))
                    mean_power = float(np.sum(abs(trace[96:160]) ** 2) / 64.)
                    maximum_power_diff = max(maximum_power_diff, abs(power - 10*np.log10(mean_power)))
                    checks += 1
        assert greatest < 1e-9 and maximum_power_diff < 1e-11 and checks > 0
        assert original["dates"][day]["reconstructed_old_readout_max_error"] < 2e-12
        result[day] = dict(actual_complex_traces=checks,
                           independent_readout_values=checks * 2 * 6 * 2,
                           max_absolute_readout_error=greatest,
                           max_matching_power_error_db=maximum_power_diff)
    (HERE/"verification.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                                         encoding="utf-8")


if __name__ == "__main__":
    run()
