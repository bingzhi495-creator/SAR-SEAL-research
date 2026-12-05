"""Compare fixed multitaper line-energy and orthogonal controls on measured IW2."""

import argparse
import json
from pathlib import Path
from runpy import run_path

import numpy as np
from scipy.signal.windows import dpss


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "denmark_iw2_multitaper"
NEW_ARMS = ("dpss_three", "line_projection", "orthogonal_projection")


def analysis_weights(n):
    tapers, ratios = dpss(n, 2.0, Kmax=3, return_ratios=True)
    np.testing.assert_allclose(tapers @ tapers.T, np.eye(3), atol=1e-12)
    assert np.all(ratios > .9)
    unit = np.sum(tapers, axis=1)
    unit /= np.linalg.norm(unit)
    rotated = np.roll(unit, 1)
    rotated -= np.dot(rotated, unit) * unit
    rotated /= np.linalg.norm(rotated)
    np.testing.assert_allclose([np.dot(unit, rotated), np.linalg.norm(rotated)], [0, 1], atol=1e-12)
    return tapers, unit, rotated


def line_spectra(rc):
    tapers, line, wrong = analysis_weights(len(rc))
    weighted = rc[None] * tapers[:, :, None]
    eigenspectra = np.fft.fftshift(np.fft.fft(weighted, norm="ortho", axis=1), axes=1)
    total = np.sum(np.abs(eigenspectra) ** 2, axis=0)
    pooled = total / len(tapers)

    def score(response):
        aligned = np.abs(np.sum(eigenspectra * response[:, None, None], axis=0)) ** 2
        proportion = np.divide(aligned, total, out=np.zeros_like(total), where=total > 0)
        return pooled * np.clip(proportion, 0, 1) ** 2

    return dict(zip(NEW_ARMS, (pooled, score(line), score(wrong)), strict=True))


def verify_synthetic():
    n, k = 64, 9
    pure = np.exp(2j * np.pi * k * np.arange(n) / n)[:, None]
    spectra = line_spectra(pure)
    at = k + n // 2
    np.testing.assert_allclose(spectra["dpss_three"][at], spectra["line_projection"][at], rtol=1e-13)
    np.testing.assert_allclose(spectra["orthogonal_projection"][at], 0, atol=1e-24)
    after = line_spectra((2 + 3j) * pure)
    for arm in spectra:
        np.testing.assert_allclose(after[arm], 13 * spectra[arm], rtol=1e-12, atol=1e-13)


def verify_original(output):
    for name in ("lock.json", "results.json"):
        old = json.loads((BASE / name).read_bytes())["groups"]
        fresh = json.loads((output / name).read_bytes())["groups"]
        for g, original in old.items():
            for arm in NEW_ARMS:
                del fresh[g]["arms"][arm]
            if fresh[g] != original:
                raise ValueError(f"Changed original public groups in {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official_archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify_synthetic()
    base = run_path(str(BASE / "study.py"))
    base["run"](args.official_archive, args.output, additional_spectra=line_spectra,
                protocol=HERE / "PROTOCOL_ZH.md")
    verify_original(args.output)
