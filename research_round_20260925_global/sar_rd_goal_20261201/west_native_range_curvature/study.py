"""Test local complex range curvature on ordinary native VH alarm windows."""

from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent / "west_interleaved_native_look" / "study.py"
ARMS = ("curvature_one", "phase_control_one", "curvature_two", "phase_control_two", "no_curvature")
LIMITS = (-12., -9., -6., -3., 0., 3., 6., 9.)
MATCHED = (-6., -3., 0.)
ANCHOR = np.array((5, 11))
READ_COLUMNS = np.array((8, 2, 3, 4, 12, 13, 14))


def measure(samples):
    wave = np.asarray(samples, dtype=np.complex128).reshape(-1, 64, 17)
    support = ((abs(wave[..., np.r_[ANCHOR, READ_COLUMNS]]) ** 2).sum(axis=1) > 0).all(axis=1)
    support &= np.isfinite(wave).all(axis=(1, 2))
    answer = np.full((len(wave), len(ARMS)), np.nan)
    if not support.any():
        return answer

    spectrum = np.fft.fft(wave[support] * np.hanning(64)[None, :, None], n=128, axis=1)
    power = abs(spectrum) ** 2
    peak = power[..., ANCHOR].sum(axis=2).argmax(axis=1)
    spatial = spectrum[np.arange(len(peak)), peak]
    center = spatial[:, READ_COLUMNS]
    floor = power.mean(axis=(1, 2)) * 1e-12

    def reject_power(energy):
        guard = np.median(energy[:, 1:], axis=1)
        return 10 * (np.log10(np.maximum(guard, floor)) - np.log10(np.maximum(energy[:, 0], floor)))

    curvature = []
    for offset in (1, 2):
        local = (spatial[:, READ_COLUMNS - offset] + spatial[:, READ_COLUMNS + offset]) * .5
        curvature.extend((reject_power(abs(center - local) ** 2),
                          reject_power(abs(center) ** 2 + abs(local) ** 2)))
    answer[support] = np.column_stack((*curvature, reject_power(abs(center) ** 2)))
    return answer


def main():
    engine = runpy.run_path(str(ENGINE))["main"]
    with patch.dict(engine.__globals__, dict(HERE=HERE, ARMS=ARMS, LIMITS=LIMITS, MATCHED=MATCHED,
                                            measure=measure)):
        engine()


if __name__ == "__main__":
    main()
