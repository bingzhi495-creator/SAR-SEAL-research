"""Apply an equal-energy Hann and two-DPSS blend to the original Danish assay."""

import argparse
import json
from pathlib import Path
from runpy import run_path

import numpy as np
from scipy.signal.windows import dpss


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "denmark_iw2_multitaper"
ARM = "equal_energy_mix"


def blend(rc, power_spectrum):
    n = len(rc)
    hann = np.hanning(n)
    first, second = dpss(n, 1.5, Kmax=2)
    mono = power_spectrum(rc, hann / np.linalg.norm(hann))
    pooled = (power_spectrum(rc, first) + power_spectrum(rc, second)) / 2
    return {ARM: (mono + pooled) / 2}


def check_baseline(output):
    for name in ("lock.json", "results.json"):
        old = json.loads((BASE / name).read_bytes())["groups"]
        fresh = json.loads((output / name).read_bytes())["groups"]
        for group, record in fresh.items():
            del record["arms"][ARM]
            if old[group] != record:
                raise ValueError(f"Changed original spectrum arms in {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official_archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    base = run_path(str(BASE / "study.py"))
    spectrum = base["power_spectrum"]
    impulse = np.eye(64)
    expected = np.ones(64) / 64
    np.testing.assert_allclose(blend(impulse, spectrum)[ARM].sum(axis=0).sum(), expected.sum(), atol=1e-12)
    base["run"](args.official_archive, args.output, additional_spectra=lambda rc: blend(rc, spectrum),
                protocol=HERE / "PROTOCOL_ZH.md")
    check_baseline(args.output)
