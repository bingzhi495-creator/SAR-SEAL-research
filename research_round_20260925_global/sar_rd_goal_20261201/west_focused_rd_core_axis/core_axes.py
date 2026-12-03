"""Compute centered undirected axes in jointly registered bright-core windows."""
from dataclasses import dataclass

import numpy as np

SIDE = 5
CORE = slice(2, 7)
Y, X = np.mgrid[-2:3, -2:3] * 20
COORD = np.stack((X, -Y), axis=-1)
_J, _I = np.ogrid[-4:5, -4:5]
OUTER = np.maximum(abs(_J), abs(_I)) >= 3


@dataclass(frozen=True)
class BrightCore:
    center: np.ndarray
    axis: complex
    anisotropy: float
    scale_m: float
    effective_cells: float
    contrast: float


def moment(core, background):
    if core.shape != (SIDE, SIDE) or not np.isfinite(core).all():
        raise ValueError("Expected all measured positions in a 5 × 5 core")
    weights = np.maximum(np.asarray(core, float) - background, 0)
    total = weights.sum()
    if total <= 0:
        return None
    w = weights / total
    effective = 1 / (w**2).sum()
    if effective < 3 - 1.e-12:
        return None
    center = (w[..., None] * COORD).sum(axis=(0, 1))
    x, y = np.moveaxis(COORD - center, -1, 0)
    z = ((x + 1j * y)**2 * w).sum()
    trace = ((x*x + y*y) * w).sum()
    if trace <= 0 or abs(z) < .10 * trace:
        return None
    return BrightCore(center, complex(z / abs(z)), float(abs(z) / trace),
                      float(np.sqrt(trace)), float(effective), float(core.max() - background))


def readout(window, valid):
    if not valid[CORE, CORE].all() or int((OUTER & valid).sum()) < 30:
        return None
    return moment(window[CORE, CORE], np.median(window[OUTER & valid]))


def orientation(rd, focus):
    # The complex axis contains twice the unoriented angle.
    actual = rd.axis * focus.axis.conjugate()
    mirror_east = rd.axis * focus.axis
    return np.array([actual.real, mirror_east.real, actual.imag])
