"""Same-Doppler strong-flank contrast and matched controls."""
from pathlib import Path
import runpy

import numpy as np
from torch import cat, nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
MODEL = runpy.run_path(str(HERE.parent / "opensar_cyclic_doppler/model.py"))
ARMS = ("original", "same_max", "same_mean", "shifted")
HANN = np.hanning(64)[:, None]


def contrasts(central, reference, floor):
    db = 10 * np.log10((central + floor) / (reference + floor))
    return np.clip(db, -30, 30) / 15


def channels_from_power(power):
    if power.shape != (64, 33) or not np.isfinite(power).all() or np.any(power < 0):
        raise ValueError("Expected nonnegative power on all 64 by 33 bins")
    central = np.sort(power[:, 13:20], axis=1)[:, -3:].mean(axis=1)
    left = np.quantile(power[:, :8], .75, axis=1)
    right = np.quantile(power[:, 25:], .75, axis=1)
    background = np.median(np.concatenate((power[:,:8],power[:,25:]),axis=1))
    floor = max(float(power.max()) * 1e-12, 1e-300)
    shared = contrasts(central, background, floor)
    a = np.maximum(np.roll(left, -8), np.roll(right, 8))
    b = np.maximum(np.roll(left, 8), np.roll(right, -8))
    choices = {
        "same_max": contrasts(central, np.maximum(left, right), floor),
        "same_mean": contrasts(central, .5*(left+right), floor),
        "shifted": .5*(contrasts(central, a, floor)+contrasts(central, b, floor)),
    }
    return {name: np.stack((shared, contrast)).astype(np.float32) for name,contrast in choices.items()}


def features(waveform, rate):
    spectrum, figures = MODEL["encode"](waveform, rate)
    power = np.abs(np.fft.fft(waveform[32:96] * HANN, axis=0, norm="ortho")) ** 2
    return dict(figures, map=spectrum, **channels_from_power(power))


class FlankModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.old = MODEL["SpectrumHead"](True)
        self.add = nn.Conv1d(2, 8, kernel_size=5)
        self.last = nn.Linear(16, 1)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, maps, manual, additional):
        pad = F.pad(additional,(2,2),mode="circular")
        z = F.gelu(self.add(pad))
        summary = cat((z.mean(dim=-1), z.amax(dim=-1)), dim=1)
        return self.old(maps,manual) + self.last(summary).squeeze(1)
