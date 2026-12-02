"""Fit the same compact object/identity head with or without wake context."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / name) for name in ("west_grd_polar_contrast", "west_grd_polar_expanded")]
from budget import make_plans
from heads import (Bank, DIAGNOSTIC_FIELDS, MARGINAL_FIELDS, MAX_ITERATIONS, PAIR_FIELDS,
                   RIDGE, TRAIN_DAY, audit, design, labelled, read_calls)
from train_expanded import july_head
from wake_features import BRANCHES, FIELDS

ARMS = ("july_aligned", "same_support", *("wake_" + n for n in BRANCHES))


@dataclass
class WakeBank(Bank):
    wake_ready: np.ndarray
    wake: dict[str, np.ndarray]


def open_bank(data, project, day, scope):
    source = audit.ordinary(data / HERE.name / f"{day}_wake.npz")
    with np.load(source, allow_pickle=False) as item:
        def get(name):
            return item[f"{scope}_{name}"]

        calls, solo, peak, ready, wake_ready = (get(k) for k in ("calls", "vh_solo", "vh_solo_peak", "ready", "wake_ready"))
        marginal, real, diagnostics = (
            np.column_stack([get(k) for k in fields]) for fields in (MARGINAL_FIELDS, PAIR_FIELDS, DIAGNOSTIC_FIELDS))
        wake = {b: np.column_stack([get(f"{b}_{field}") for field in FIELDS]) for b in BRANCHES}
    original, _, _ = read_calls(data, project, day, scope)
    np.testing.assert_array_equal(calls, original)
    assert solo.dtype == ready.dtype == wake_ready.dtype == bool
    assert (wake_ready <= ready).all() and (ready <= solo).all()
    assert np.isfinite(peak[solo]).all() and np.isnan(peak[~solo]).all()
    for block in (marginal, real, diagnostics):
        assert np.isfinite(block[ready]).all() and np.isnan(block[~ready]).all()
    for block in wake.values():
        assert np.isfinite(block[wake_ready]).all() and np.isnan(block[~wake_ready]).all()
    empty = np.full((len(calls), 2), np.nan)
    return WakeBank(calls, solo, peak, ready, marginal, real, None, diagnostics,
                    np.zeros_like(ready), empty, empty, wake_ready, wake)


def design_wake(bank, rows, name):
    raw = design(bank, rows, "aligned")
    if name.startswith("wake_"):
        raw[:, -2:] = bank.wake[name.removeprefix("wake_")][rows]
    return raw


def fit(data, project):
    bank = open_bank(data, project, TRAIN_DAY, "train")
    known_rows, roles, label_notes = labelled(data, project, TRAIN_DAY, bank.calls)
    models, fitting = {}, {}
    for name in ARMS:
        allowed = bank.ready if name == "july_aligned" else bank.wake_ready
        use = allowed[known_rows]
        rows, y = known_rows[use], roles[use]
        if name == "july_aligned":
            assert np.bincount(y, minlength=3).tolist() == [64, 66, 69]
        plan = make_plans(y, {})["july_only"]
        raw = design_wake(bank, rows, name)
        model, note = july_head(raw, plan, "aligned")
        _, presence, identity = model.apply(raw)
        mask = y > 0
        note.update(roles=np.bincount(y, minlength=3).tolist(), coefficient_slots=int(model.weights.size),
                    effective_inputs=int((raw.std(axis=0) > 1e-9).sum()),
                    identity_auc_training=float(roc_auc_score(y[mask] == 2, identity[mask])),
                    presence_auc_training=float(roc_auc_score(mask, presence)))
        models[name] = model
        fitting[name] = note
    return models, dict(july_selection=label_notes, stats=fitting, day=TRAIN_DAY,
                        ridge=RIDGE, iteration_limit=MAX_ITERATIONS)


def scores(bank, models):
    weak = np.where(bank.solo, np.clip((8. - bank.solo_peak) / 8., 0., 1.), 0.)
    output = {"original": np.zeros(len(weak)), "single_vh_weak": weak}
    for name, model in models.items():
        first = name == "july_aligned"
        mask = bank.ready if first else bank.wake_ready
        reference = weak if first else output["july_aligned"]
        score = reference.copy()
        if mask.any():
            score[mask] = 1. - model.apply(design_wake(bank, mask, name))[0]
        np.testing.assert_array_equal(score[~mask], reference[~mask])
        output[name] = score
    return output
