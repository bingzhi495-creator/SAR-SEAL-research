"""Deterministic, role-matched duplication control for early identity training."""
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

PRESENCE_MASS = np.array([.2, .4, .4])
IDENTITY_MASS = np.array([0., .4, .4])
JULY_SLOT = "july"


@dataclass(frozen=True)
class TrainingPlan:
    indices: np.ndarray
    roles: np.ndarray
    slots: tuple[str, ...]
    presence_weight: np.ndarray
    identity_weight: np.ndarray


def _roles(raw, allowed, cohort):
    x = np.asarray(raw)
    if x.ndim != 1 or (x.size and x.dtype.kind not in "iu") or not np.isin(x, allowed).all():
        raise ValueError(f"Unexpected role labels for {cohort}: use integer codes {allowed}")
    return x.astype(np.intp, copy=False)


def _weights(roles, mass):
    counts = np.bincount(roles, minlength=len(mass))
    return mass[roles] / counts[roles]


def make_plans(july_roles, may_roles_by_date: Mapping[str, np.ndarray], *, seed=20261203,
               july_repeat_eligible=None):
    """Return plans for July, July plus duplicated July, and July plus real May.

    Index the input features as July followed by May in ascending date-key
    order, preserving each array's native order. Role 0 is weak background,
    role 1 is known nonship, and role 2 is a known ship. May supplies only
    known objects. Each added scene is a slot in both augmented plans, with
    identical class counts and weights. The control fills it with July objects
    drawn without replacement within repeated, deterministic class cycles.
    An optional July mask restricts this draw, for example to the historical RD
    score cutoff, while every original July row remains in the base cohort.
    """
    july = _roles(july_roles, (0, 1, 2), JULY_SLOT)
    if set(np.unique(july)) != {0, 1, 2}:
        raise ValueError("July must contain weak background, known nonships, and ships")
    if JULY_SLOT in may_roles_by_date:
        raise ValueError("The July slot is reserved for the original training cohort")
    may = {date: _roles(raw, (1, 2), date) for date, raw in sorted(may_roles_by_date.items())}
    pool = np.ones(len(july), dtype=bool) if july_repeat_eligible is None else np.asarray(july_repeat_eligible)
    if pool.dtype != bool or pool.shape != july.shape:
        raise ValueError("The optional duplicate draw mask must be Boolean and aligned to July")
    source_roles = np.concatenate([july, *may.values()])
    nj = len(july)
    extra = source_roles[nj:]
    all_indices = np.arange(len(source_roles))
    duplicate = all_indices.copy()
    for role in (1, 2):
        slots = nj + np.flatnonzero(extra == role)
        if not len(slots):
            continue
        available = np.flatnonzero((july == role) & pool)
        if not len(available):
            raise ValueError(f"No eligible July role {role} for the corresponding May duplicate slots")
        rng = np.random.default_rng(np.random.SeedSequence([seed, role]))
        shuffled = rng.permutation(available)
        duplicate[slots] = np.resize(shuffled, len(slots))
    all_slots = (JULY_SLOT,) * nj + tuple(date for date, rows in may.items() for _ in rows)
    july_presence = _weights(july, PRESENCE_MASS)
    augmented_presence = np.r_[july_presence, np.zeros(len(extra))]
    augmented_identity = _weights(source_roles, IDENTITY_MASS)
    return {
        "july_only": TrainingPlan(all_indices[:nj], july, all_slots[:nj], july_presence,
                                  _weights(july, IDENTITY_MASS)),
        "july_repeat": TrainingPlan(duplicate, source_roles, all_slots, augmented_presence, augmented_identity),
        "may_add": TrainingPlan(all_indices, source_roles, all_slots, augmented_presence, augmented_identity),
    }


def july_normalizer(features):
    """Fit per-feature center and scale exclusively on observed July rows."""
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty matrix of finite July features")
    scale = x.std(axis=0)
    scale[scale <= 1e-9] = 1.
    return x.mean(axis=0), scale
