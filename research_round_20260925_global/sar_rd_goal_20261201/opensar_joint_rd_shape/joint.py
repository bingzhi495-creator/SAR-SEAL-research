"""Use measured joint RD power or same-marginal controls in one residual head."""
from pathlib import Path
import runpy

import numpy as np
from torch import cat, nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
BASE_MODEL = runpy.run_path(str(HERE.parent / "opensar_cyclic_doppler/model.py"))
ARMS = ("original", "joint", "independent", "block")
HANN = np.hanning(64)[:, None]


def power_map(signal):
    power = np.abs(np.fft.fft(signal[32:96] * HANN, axis=0, norm="ortho")) ** 2
    bands = power.reshape(16, 4, 33).sum(axis=1)
    total = bands.sum()
    return bands / total if total > 0 else np.full((16, 33), 1 / (16 * 33))


def marginal_product(power):
    total = power.sum()
    if total <= 0:
        return np.zeros_like(power)
    return np.outer(power.sum(axis=1), power.sum(axis=0)) / total


def local_destroy(power):
    matrix = power.copy()
    for offset in (0, 1):
        for f in range(8):
            rows = np.array([f + offset, f + 8 + offset]) % 16
            for column in range(offset, 32, 2):
                cols = [column, column + 1]
                block = np.ix_(rows, cols)
                matrix[block] = marginal_product(matrix[block])
    return matrix


def display(power):
    # A uniform cell is zero dB for every arm.
    return (np.clip(10 * np.log10(np.maximum(power * power.size, 1e-12)), -40, 40) / 20
            ).astype(np.float32)[None, :, :]


def features(signal, rate):
    spectrum, hand = BASE_MODEL["encode"](signal, rate)
    power = power_map(signal)
    post = {"joint": power, "independent": marginal_product(power), "block": local_destroy(power)}
    for control in ("independent", "block"):
        for axis in (0, 1):
            if not np.allclose(post[control].sum(axis=axis), power.sum(axis=axis), atol=1e-12, rtol=0):
                raise ValueError("Linear RD marginal changed under control")
    return dict(hand, map=spectrum, **{name: display(p) for name, p in post.items()})


class JointHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Conv2d(1, 4, kernel_size=3)
        self.second = nn.Conv2d(4, 4, kernel_size=3)
        self.score = nn.Linear(16, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    @staticmethod
    def expand(x):
        return F.pad(F.pad(x, (1, 1, 0, 0)), (0, 0, 1, 1), mode="circular")

    def forward(self, x):
        a = F.gelu(self.first(self.expand(x)))
        b = F.gelu(self.second(self.expand(a)))
        center = b[:, :, :, 8:25]
        flank = cat((b[:, :, :, :8], b[:, :, :, 25:]), dim=-1)
        measures = []
        for part in (center, flank):
            measures.extend((part.mean(dim=(-1, -2)), part.amax(dim=(-1, -2))))
        return self.score(cat(measures, dim=1)).squeeze(1)


class JointModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.old = BASE_MODEL["SpectrumHead"](True)
        self.joint = JointHead()

    def forward(self, spectra, hand, image):
        return self.old(spectra, hand) + self.joint(image)
