"""Fuse nonnegative score penalties from measured earlier observations."""

import numpy as np


def historical_dates(target, available):
    return tuple(sorted(set(day for day in available if day < target)))


def fuse(penalties, support):
    assert penalties.ndim == 3 and support.shape == (len(penalties), penalties.shape[-1])
    assert len(penalties) and np.all((0 <= penalties) & (penalties <= 1))
    assert not np.any(np.where(support[:, None], 0., penalties))
    recent = np.zeros_like(penalties[0])
    for penalty, observed in zip(penalties, support, strict=True):
        recent = np.where(observed[None], penalty, recent)
    strongest = np.max(penalties, axis=0)
    repeated = (np.sort(penalties, axis=0)[-2] if len(penalties) > 1
                else np.zeros_like(recent))
    guarded = np.where(support.sum(axis=0)[None] >= 2, repeated, recent)
    return dict(recent=recent, strongest=strongest, repeated=repeated, guarded=guarded)
