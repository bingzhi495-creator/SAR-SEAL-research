"""Equal-support adaptive, scalar, and phase-rotated coherence readouts."""

import numpy as np

SHRINK = .25


def _coherence(x, steering, metric):
    a, b = np.linalg.solve(metric, np.column_stack((x, steering))).T
    norm = np.vdot(x, a).real * np.vdot(steering, b).real
    return float(np.clip(abs(np.vdot(steering, a)) ** 2 / norm, 0., 1.))


def ace(primary, secondary):
    """Read a candidate vector against independent range-reference vectors.

    Unit-energy secondary vectors estimate covariance shape, then identity
    shrinkage regularizes the inverse. The quarter-cycle phase ramp changes
    the orientation of the covariance while preserving its eigenvalues.
    """
    x = np.asarray(primary, dtype=complex)
    y = np.asarray(secondary, dtype=complex)
    if (x.ndim != 1 or y.ndim != 2 or y.shape[1] != len(x) or len(y) < len(x)
            or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.any(x)):
        raise ValueError("Expected a finite nonzero primary and sufficient secondary vectors")
    length = np.linalg.norm(y, axis=1)
    if (length == 0.).any():
        raise ValueError("Every secondary vector must have nonzero energy")
    reference = y / length[:, None]
    steering = np.ones(len(x), dtype=complex)
    iid = np.eye(len(x), dtype=complex)
    c = (1. - SHRINK) * reference.T @ reference.conj() / len(y) + SHRINK * iid / len(x)
    phase = np.exp(2j * np.pi * np.arange(len(x)) / 4.)
    rotated = phase[:, None] * c * phase.conj()[None, :]
    return {"actual": _coherence(x, steering, c), "rotated": _coherence(x, steering, rotated),
            "iid": _coherence(x, steering, iid)}
