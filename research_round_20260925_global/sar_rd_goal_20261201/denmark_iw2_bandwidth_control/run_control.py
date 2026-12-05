"""Test an analytic width-matched fixed-count control for the Danish multitaper result."""

import argparse
import json
from pathlib import Path
from runpy import run_path

import numpy as np
from scipy.signal.windows import dpss


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "denmark_iw2_multitaper"


def width(frequency, response):
    begin, *_, end = np.flatnonzero(response >= response.max() / 2)
    return float(frequency[end] - frequency[begin])


def ideal_control():
    n = 64
    u = np.linspace(-8, 8, 16001)
    phase = np.exp(-2j * np.pi * np.outer(u, np.arange(n)) / n)
    taper = np.hanning(n)
    hann = np.abs(phase @ (taper / np.linalg.norm(taper))) ** 2
    dual_dpss = np.mean(np.abs(phase @ dpss(n, 1.5, Kmax=2).T) ** 2, axis=1)
    target = width(u, dual_dpss)

    def compare(shift):
        response = (np.interp(u + shift, u, hann) + np.interp(u - shift, u, hann)) / 2
        return width(u, response)

    low, high = 0.0, 1.5
    if not compare(low) < target < compare(high):
        raise ValueError("No bracketing shift for ideal half-power width")
    for _ in range(30):
        middle = (low + high) / 2
        if compare(middle) < target:
            low = middle
        else:
            high = middle
    achieved = compare(high)
    if abs(achieved - target) >= .005:
        raise ValueError("The ideal width is not matched within tolerance")
    return dict(symmetric_shift_bins=high, ideal_dpss_full_half_power_width_bins=target,
                ideal_hann_full_half_power_width_bins=width(u, hann),
                ideal_matched_hann_full_half_power_width_bins=achieved)


def validate_original(output):
    for filename in ("lock.json", "results.json"):
        old = json.loads((BASE / filename).read_bytes())["groups"]
        fresh = json.loads((output / filename).read_bytes())["groups"]
        for number, record in old.items():
            expanded = fresh[number]
            del expanded["arms"]["matched_hann"]
            if expanded != record:
                raise ValueError(f"Changed original groups in {filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official_archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    entry = run_path(str(BASE / "study.py"))
    entry["run"](args.official_archive, args.output, bandwidth_control=ideal_control(),
                 protocol=HERE / "PROTOCOL_ZH.md")
    validate_original(args.output)
