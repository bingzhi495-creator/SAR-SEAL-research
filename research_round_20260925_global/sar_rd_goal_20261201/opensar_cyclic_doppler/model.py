"""Doppler-periodic and zero-boundary variants for the same native RD input."""
from pathlib import Path
import runpy

import numpy as np
from torch import cat, nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
REFERENCE = runpy.run_path(str(HERE.parent / "rd_disjoint_spectral_rank" / "study.py"))
RANGE_BANDS = (slice(0, 8), slice(8, 13), slice(13, 15), slice(15, 18),
               slice(18, 20), slice(20, 25), slice(25, 33))
HANN = np.hanning(64)[:, None]


def encode(waveform, doppler_rate=0.0):
    hand = REFERENCE["feature_sets"](waveform, doppler_rate)
    plane = np.abs(np.fft.fft(waveform[32:96] * HANN, axis=0, norm="ortho")) ** 2
    background = np.median(plane[:, np.r_[0:8, 25:33]])
    floor = max(float(plane.max()) * 1e-12, 1e-300)
    grouped = [plane[:, band].mean(axis=1) for band in RANGE_BANDS]
    grouped.append(plane[:, 8:25].max(axis=1))
    contrast = 10 * np.log10((np.array(grouped) + floor) / (background + floor))
    return (np.clip(contrast, -40, 40) / 20).astype(np.float32), hand


def shift_waveform(waveform, steps):
    phase = np.exp(2j * np.pi * steps * np.arange(len(waveform)) / 64)
    return waveform * phase[:, None]


class SpectrumHead(nn.Module):
    def __init__(self, periodic):
        super().__init__()
        self.mode = "circular" if periodic else "constant"
        self.local = nn.Conv1d(8, 12, kernel_size=5)
        self.wide = nn.Conv1d(12, 12, kernel_size=5, dilation=2)
        self.score = nn.Linear(33, 1)

    def forward(self, spectra, hand):
        local = F.gelu(self.local(F.pad(spectra, (2, 2), mode=self.mode)))
        wide = F.gelu(self.wide(F.pad(local, (4, 4), mode=self.mode)))
        pooled = cat((wide.mean(dim=-1), wide.amax(dim=-1), hand), dim=1)
        return self.score(pooled).squeeze(1)
