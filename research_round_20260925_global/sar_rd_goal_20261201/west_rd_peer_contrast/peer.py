"""Read matched nearby RD competitors and fit equally sized correction heads."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree, distance
from scipy.special import expit

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_rd_budget_integer"))
from fit_budget import EARLY, labelled, open_bank

RADIUS = 1200.
GUARD = 200.
SCORE_BAND = .75
RADIUS_DIAGNOSTICS = (400., 800., RADIUS)
MIN_PEERS = 3
MAX_PEERS = 12
SEED = 56287
PAIR_SCORE_BAND = 1.
RIDGE = .05
MODES = ("absolute", "local", "remote", "local_pair")


@dataclass
class Peers:
    calls: np.ndarray
    xy: np.ndarray
    own: np.ndarray
    local: np.ndarray
    remote: np.ndarray
    supported: np.ndarray
    measured: np.ndarray
    peer_count: np.ndarray
    donor_distance: np.ndarray


def medians(xy, z, x, valid):
    ids = np.flatnonzero(valid)
    local = np.zeros_like(x)
    count = np.zeros(len(xy), dtype=int)
    if not len(ids):
        return local, count
    valid_xy = xy[ids]
    nearby = cKDTree(valid_xy).query_ball_point(valid_xy, RADIUS)
    for pos, hits in zip(ids, nearby, strict=True):
        neighbors = ids[hits]
        d2 = np.square(xy[neighbors] - xy[pos]).sum(axis=1)
        ready = (d2 > GUARD**2) & (np.abs(z[neighbors] - z[pos]) <= SCORE_BAND)
        selected = neighbors[ready][np.lexsort((neighbors[ready], d2[ready]))[:MAX_PEERS]]
        count[pos] = len(selected)
        if len(selected) >= MIN_PEERS:
            local[pos] = np.median(x[selected], axis=0)
    return local, count


def remote_donors(xy, z, count, day):
    actual = count >= MIN_PEERS
    donors = np.arange(len(xy))
    layers = np.column_stack((np.floor(z / .5).astype(int), np.digitize(count, [5, 8])))
    rng = np.random.default_rng(np.random.SeedSequence([SEED, int(day)]))
    for layer in np.unique(layers[actual], axis=0):
        group = np.flatnonzero(actual & np.all(layers == layer, axis=1))
        perm = rng.permutation(group)
        donors[perm] = np.roll(perm, len(perm)//2)
    d = np.sqrt(np.square(xy - xy[donors]).sum(axis=1))
    return donors, d, actual & (d > 2 * RADIUS)


def load(data, project, day, scope):
    a = open_bank(data, project, day, scope)
    xy = a.calls[:, 1:] * 20.
    local, count = medians(xy, a.calls[:, 0], a.variables[:, 2:], a.valid)
    ids, d, support = remote_donors(xy, a.calls[:, 0], count, day)
    assert not np.any(support & ~a.valid)
    return Peers(a.calls, xy, a.variables, local, local[ids], support, a.valid, count, d)


def paired_rows(xy, score, y, radius):
    positive, negative = np.flatnonzero(y > 0), np.flatnonzero(y < 0)
    dx = distance.cdist(xy[positive], xy[negative])
    gap = np.abs(score[positive, None] - score[negative][None, :])
    a, b = np.where((dx <= radius) & (gap <= PAIR_SCORE_BAND))
    return positive[a], negative[b]


def objective(w, x, y, pairs):
    yz = y * (x @ w)
    weights = np.where(y > 0., .5 / np.count_nonzero(y > 0.), .5 / np.count_nonzero(y < 0.))
    value = float(np.dot(weights, np.logaddexp(0., -yz)))
    gradient = -(weights * y * expit(-yz)) @ x
    if len(pairs):
        dz = pairs @ w
        value = .5 * (value + np.logaddexp(0., -dz).mean())
        gradient = .5 * (gradient - expit(-dz) @ pairs / len(dz))
    penalty = np.r_[0., w[1:]]
    return value + .5 * RIDGE * float(penalty @ penalty), gradient + RIDGE * penalty


def design(own, average, mean, spread, mode):
    core = np.tanh((own - mean) / spread)
    if mode == "absolute":
        rest = np.square(core[:, 2:])
    else:
        rest = np.tanh((own[:, 2:] - average) / spread[2:])
    return np.column_stack((np.ones(len(own)), core, rest))


def fit(data, project):
    values, local, distant, labels, pairs, notes = [], [], [], [], [], {}
    n = 0
    for day in EARLY:
        b = load(data, project, day, "train")
        ids, roles, _ = labelled(data, project, day, b.calls)
        known = roles > 0
        use = b.supported[ids] & known
        ids = ids[use]
        y = np.where(roles[use] == 2, 1., -1.)
        values.append(b.own[ids])
        local.append(b.local[ids])
        distant.append(b.remote[ids])
        labels.append(y)
        a, c = paired_rows(b.xy[ids], b.calls[ids, 0], y, RADIUS)
        pairs.extend(zip(n+a, n+c, strict=True))
        n += len(ids)
        notes[day] = dict(known_before_common=int(known.sum()), train_ships=int((y > 0).sum()),
                          train_explicit_nonship=int((y < 0).sum()), near_pair_count=len(a),
                          near_unique_ships=len(np.unique(a)), near_unique_nonships=len(np.unique(c)),
                          all_candidate_windows=len(b.calls), shared_supported=int(b.supported.sum()))
    own, near, far, y = np.vstack(values), np.vstack(local), np.vstack(distant), np.concatenate(labels)
    median = np.median(own, axis=0)
    q1, q3 = np.quantile(own, (.25,.75), axis=0)
    spread = np.maximum((q3-q1) / 1.349, .1)
    a, c = np.asarray(pairs, dtype=int).reshape(-1,2).T
    assert len(a) > 0 and (y > 0.).any() and (y < 0.).any()
    models, receipts = {}, {}
    for arm in MODES:
        x = design(own, far if arm == "remote" else near, median, spread, arm)
        diff = x[a] - x[c] if arm == "local_pair" else np.empty((0, x.shape[1]))
        run = minimize(objective, np.zeros(x.shape[1]), args=(x, y, diff), method="L-BFGS-B",
                       jac=True, options={"maxiter": 160, "ftol": 1e-12, "gtol": 1e-8})
        assert run.success and x.shape[1] == 13
        models[arm] = run.x
        score = x @ run.x
        receipts[arm] = dict(iterations=int(run.nit), loss=float(run.fun), pair_training_edges=len(diff),
                             fit_correct_local_pairs=int((score[a] > score[c]).sum()),
                             fit_local_pair_ties=int((score[a] == score[c]).sum()))
    serial = np.concatenate((median, spread, *models.values())).astype("<f8")
    return (median, spread, models), dict(training_dates=notes, fits=receipts,
        coefficient_sha256=sha256(serial.tobytes()).hexdigest(), coefficient_slots=13,
        uses_weak_background_as_negative=False, late_reference_used=False)


def corrections(bank, trained):
    mean, spread, models = trained
    use = bank.supported
    out = {"original": np.zeros(len(use))}
    for mode, coef in models.items():
        peer = bank.remote if mode == "remote" else bank.local
        x = design(bank.own[use], peer[use], mean, spread, mode)
        delta = np.zeros(len(use))
        delta[use] = -expit(-(x @ coef))
        assert np.all((-1. <= delta) & (delta <= 0.)) and np.all(delta[~use] == 0.)
        out[mode] = delta
    return out