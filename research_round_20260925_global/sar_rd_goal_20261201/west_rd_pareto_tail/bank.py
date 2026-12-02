"""Read ordinary RD windows without materializing new per-candidate payloads."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

from tail import SHAPES, TAIL_POINTS, conditional_nll, local_model, predicted

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_rd_budget_integer"))
from fit_budget import audit, read_rd
sys.path.insert(0, str(PUBLIC / "west_grd_tile_recovery"))
from study_edge import original

MODELS = ("empirical", "exponential", "pareto")
MIN_HALF = 64
BATCH = 128
OFFSETS = np.column_stack(np.indices((33, 33)).reshape(2, -1)) - 16
D2 = np.square(OFFSETS).sum(axis=1)
RING = OFFSETS[(D2 > 8**2) & (D2 <= 16**2) & (np.abs(OFFSETS) >= 2).all(axis=1)]
QUADRANT = RING[:, 0] * RING[:, 1] > 0
HALVES = (RING[QUADRANT], RING[~QUADRANT])


@dataclass
class Bank:
    calls: np.ndarray
    valid: np.ndarray
    penalty: np.ndarray


def read_window(domain, power, points, offsets):
    rows, cols = (points[:, None, :] + offsets[None, :, :]).transpose(2, 0, 1)
    r = rows.clip(0, domain.shape[0] - 1)
    c = cols.clip(0, domain.shape[1] - 1)
    valid = (rows == r) & (cols == c) & domain[r, c]
    return valid, power[:, r, c]


def collect(data, day, scopes, shapes=None):
    calls = {scope: read_rd(data, day, scope)[0] if scope == "train"
             else original(data, day, scope) for scope in scopes}
    points, inverse = np.unique(np.vstack([a[:, 1:] for a in calls.values()]).astype(int), axis=0,
                                return_inverse=True)
    tiles = defaultdict(list)
    for i, (row, col) in enumerate(points):
        top, left = (row // 512) * 512, (col // 512) * 512
        tiles[f"{top}_{left}.npz"].append(i)

    valid = np.zeros(len(points), bool)
    penalty = np.zeros((len(points), len(MODELS)))
    forecast = np.zeros((2, len(MODELS), len(TAIL_POINTS)), dtype=np.int64)
    tested = np.zeros(2, dtype=np.int64)
    losses = np.zeros((2, len(SHAPES)))
    nll_fits = np.zeros(2, dtype=np.int64)
    for name, local_ids in tiles.items():
        path = audit.ordinary(data / "dense_polar_channels" / day / name)
        with np.load(path, allow_pickle=False) as z:
            domain = z["domain"]
            power = np.stack((z["vv"], z["vh"])).astype(float)
            origin = z["offset"]
        for start in range(0, len(local_ids), BATCH):
            ids = local_ids[start:start+BATCH]
            positions = points[ids] - origin
            assert domain[positions[:, 0], positions[:, 1]].all()
            center = power[:, positions[:, 0], positions[:, 1]]
            halves = [read_window(domain, power, positions, offsets) for offsets in HALVES]
            admission = np.logical_and.reduce([mask.sum(axis=1) >= MIN_HALF for mask, _ in halves])
            for j in np.flatnonzero(admission):
                real = [arr[:, j, mask[j]] for mask, arr in halves]
                split_models = [[local_model(pol) for pol in side] for side in real]
                if any(m is None for side in split_models for m in side):
                    continue
                valid[ids[j]] = True
                for k in range(2):
                    for p in range(2):
                        model, hold = split_models[k][p], real[1-k][p]
                        if shapes is None:
                            losses_pol = conditional_nll(model, hold)
                            if losses_pol is not None:
                                losses[p] += losses_pol
                                nll_fits[p] += 1
                        else:
                            choices = (None, 0., shapes[p])
                            estimates = np.stack([predicted(model, hold, xi) for xi in choices])
                            forecast[p] += (estimates[:, :, None] <= TAIL_POINTS).sum(axis=1)
                            tested[p] += len(hold)

                if shapes is not None:
                    measures = []
                    for p in range(2):
                        model = local_model(np.r_[real[0][p], real[1][p]])
                        assert model is not None
                        measures.append([-np.log(predicted(model, center[p, j], xi))
                                         for xi in (None, 0., shapes[p])])
                    strength = np.mean(measures, axis=0)
                    penalty[ids[j]] = np.clip((-np.log(.01) - strength) / 2., 0., 1.)

    assert np.isfinite(penalty).all() and np.count_nonzero(penalty[~valid]) == 0
    banks, start = {}, 0
    for scope, a in calls.items():
        chosen = inverse[start:start+len(a)]
        np.testing.assert_array_equal(points[chosen], a[:, 1:])
        banks[scope] = Bank(a, valid[chosen], penalty[chosen])
        start += len(a)
    result = dict(unique_candidate_windows=len(points), supported_windows=int(valid.sum()))
    if shapes is None:
        assert (nll_fits > 0).all()
        result["heldout_window_exceedance_nll"] = (losses / nll_fits[:, None]).tolist()
        result["fitted_half_windows"] = nll_fits.tolist()
    else:
        assert (tested > 0).all()
        result["heldout_cell_counts"] = tested.tolist()
        result["heldout_below_nominal_tail"] = forecast.tolist()
        result["heldout_fraction"] = (forecast / tested[:, None, None]).tolist()
    return banks, result