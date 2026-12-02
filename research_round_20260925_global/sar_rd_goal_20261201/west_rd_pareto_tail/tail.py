"""Geometry-independent peaks-over-threshold readout of calibrated relative power."""
from dataclasses import dataclass

import numpy as np


SHAPES = np.array([0., .15, .30, .45, .60, .90, 1.20])
TAIL_POINTS = np.array([.05, .01, .002])
LOG_POWER = np.log(10.) / 10.


@dataclass(frozen=True)
class LocalTail:
    background: np.ndarray
    threshold: float
    median_excess: float
    tail_mass: float


def excess(db, threshold):
    return np.expm1((np.asarray(db) - threshold) * LOG_POWER)


def local_model(data):
    sorted_db = np.sort(data)
    u = float(sorted_db[int(np.ceil(.8 * (len(sorted_db) - 1)))])
    extreme = sorted_db[sorted_db > u]
    if len(extreme) < 6:
        return None
    return LocalTail(sorted_db, u, max(float(np.median(excess(extreme, u))), .02),
                     len(extreme) / len(sorted_db))


def scale_from_median(median, shape):
    if shape == 0.:
        return median / np.log(2.)
    return median * shape / np.expm1(shape * np.log(2.))


def neglog_survival(values, scale, shape):
    t = values / scale
    if shape == 0.:
        return t
    return np.log1p(t * shape) / shape


def conditional_nll(model, testing):
    evaluation = excess(testing[testing > model.threshold], model.threshold)
    if not len(evaluation):
        return None
    return np.array([
        np.log(scale) + (1 + shape) * neglog_survival(evaluation, scale, shape).mean()
        for shape in SHAPES
        for scale in [scale_from_median(model.median_excess, shape)]
    ])


def predicted(model, targets, shape=None):
    t = np.asarray(targets)
    n = len(model.background)
    rank = (n - np.searchsorted(model.background, t, side="left") + .5) / (n + 1)
    if shape is None:
        return rank
    x = excess(np.maximum(t, model.threshold), model.threshold)
    scale = scale_from_median(model.median_excess, shape)
    probability = model.tail_mass * np.exp(-neglog_survival(x, scale, shape).clip(max=700.))
    return np.where(t > model.threshold, probability, rank)