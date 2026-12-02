"""Read the same RD candidates with two physical scales of local sea contrast."""

import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "candidate_background_control"
sys.path.insert(0, str(PREVIOUS))
import fit_and_score as prior

RADIUS = 16
PENALTY = .25
MAX_CHANGE = .75
SCORE = prior.evaluate_heads
FEATURES = {
    "coverage": (0, 1),
    "near": (0, 1, 2, 3, 4, 5),
    "far": (0, 1, 6, 7, 8, 9),
    "combined": (0, 1, 2, 4, 7, 9),
}
CENTRE = np.column_stack(np.where(np.ones((3, 3), dtype=bool))) - 1
GRID = np.column_stack(np.where(np.ones((2 * RADIUS + 1,) * 2, dtype=bool))) - RADIUS
DISTANCE2 = np.square(GRID).sum(axis=1)
NEAR = GRID[(4 ** 2 < DISTANCE2) & (DISTANCE2 <= 8 ** 2)]
FAR = GRID[(8 ** 2 < DISTANCE2) & (DISTANCE2 <= 16 ** 2)]


def read_window(domain, array, points, offsets):
    row, col = (points[:, None, :] + offsets[None, :, :]).transpose(2, 0, 1)
    inside = (row >= 0) & (row < domain.shape[0]) & (col >= 0) & (col < domain.shape[1])
    r = row.clip(0, domain.shape[0] - 1)
    c = col.clip(0, domain.shape[1] - 1)
    valid = inside & domain[r, c]
    return valid, np.where(valid[None, :, :], array[:, r, c], 0)


def describe(domain, array, points):
    mask, raw = read_window(domain, array, points, CENTRE)
    centres = np.stack([raw[:, :, 4], raw.mean(axis=2)], axis=2)
    keep = mask.all(axis=1)
    coverage, contrast = [], []
    for offsets in (NEAR, FAR):
        valid, val = read_window(domain, array, points, offsets)
        fraction = valid.mean(axis=1)
        coverage.append(fraction)
        keep &= fraction >= .5
        n = valid.sum(axis=1).clip(min=1)
        mean = val.sum(axis=2) / n
        variance = np.square(val).sum(axis=2) / n - mean ** 2
        spread = np.sqrt(variance.clip(min=.25 ** 2))
        z = (centres - mean[:, :, None]) / spread[:, :, None]
        contrast.append(z.transpose(1, 0, 2).reshape(-1, 4))
    return np.column_stack([*coverage, *contrast]), keep


def explicit(domain, array, point):
    """Independent per-cell arithmetic for a few preselected positions per pass."""
    y, x = point
    values = []
    for lo, hi in ((4, 8), (8, 16)):
        pixels = [(i, j) for i in range(-hi, hi + 1) for j in range(-hi, hi + 1)
                  if lo * lo < i * i + j * j <= hi * hi]
        actual = [(y+i, x+j) for i, j in pixels
                  if 0 <= y+i < domain.shape[0] and 0 <= x+j < domain.shape[1] and domain[y+i, x+j]]
        values.append((len(actual) / len(pixels), np.array([array[:, i, j] for i, j in actual])))
    central = array[:, y-1:y+2, x-1:x+2]
    stats = [b[0] for b in values]
    for _, v in values:
        sig = np.maximum(v.std(axis=0), .25)
        stats.extend(np.stack([(array[:, y, x] - v.mean(axis=0)) / sig,
                               (central.mean(axis=(1, 2)) - v.mean(axis=0)) / sig], axis=1).ravel())
    return stats


def original(day, data, scope):
    if scope == "train":
        with np.load(data / "peak_aligned_identity" / f"{day}_blind.npz") as src:
            return src["calls"]
    suffix = "" if scope == "full" else "_sub"
    with np.load(data / prior.OLD.name / f"{day}{suffix}_calls.npz") as src:
        return src["ordinary"]


def extract(day, data):
    scopes = ("train", "full") if day in prior.EARLY else ("full", "sub")
    calls = {k: original(day, data, k) for k in scopes}
    all_points = np.vstack([v[:, 1:] for v in calls.values()]).astype(int)
    points, inv = np.unique(all_points, axis=0, return_inverse=True)
    blocks = defaultdict(list)
    for i, (r, c) in enumerate(points):
        blocks[prior.audit.adapt.tile_name(r, c)].append(i)
    values = np.full((len(points), 10), np.nan)
    valid = np.zeros(len(points), bool)
    checked = 0
    error = 0.
    for name, ids in blocks.items():
        with np.load(data / "dense_polar_channels" / day / name) as z:
            local = points[ids] - z["offset"]
            domain = z["domain"]
            array = np.stack([z["vh"], z["vv"]]).astype("f8")
            assert domain[local[:, 0], local[:, 1]].all()
        v, use = describe(domain, array, local)
        values[ids], valid[ids] = v, use
        # Verify in deterministic tile and index order without reading reference labels.
        for row in np.flatnonzero(use)[: max(0, 10-checked)]:
            error = max(error, float(np.max(np.abs(v[row] - explicit(domain, array, local[row])))))
            checked += 1
    assert checked == 10 and error < 1e-10 and np.isfinite(values).all()
    result, counts, start = {}, {}, 0
    for scope, rows in calls.items():
        ind = inv[start:start + len(rows)]
        assert np.array_equal(points[ind], rows[:, 1:])
        result[f"{scope}_features"] = values[ind]
        result[f"{scope}_valid"] = valid[ind]
        result[f"{scope}_calls"] = rows
        counts[scope] = dict(all=len(rows), supported=int(valid[ind].sum()))
        start += len(rows)
    np.savez_compressed(data / HERE.name / f"{day}_features.npz", **result)
    put(f"support_{day}.json", dict(by_scope=counts, explicitly_verified_features=checked,
                                   max_absolute_error=error, sea_masks_unchanged=True))


def training(data):
    samples, counts = [], {}
    for day in prior.EARLY:
        x, y, outside, _ = prior.samples(day, data)
        with np.load(data / "peak_aligned_identity" / f"{day}_blind.npz") as catalog, \
                np.load(data / HERE.name / f"{day}_features.npz") as source:
            np.testing.assert_array_equal(catalog["calls"], source["train_calls"])
            index = {}
            for i, row in enumerate(catalog["features"][:, :24].astype("f8")):
                key = row.tobytes()
                assert key not in index
                index[key] = i
            ix = [index[v.tobytes()] for v in np.vstack([x, outside["random"]])]
            assert len(set(ix)) == len(ix)
            label = np.r_[y.astype(int), np.full(len(outside["random"]), 2)]
            good = source["train_valid"][ix]
            counts[day] = dict(all=Counter(label.tolist()), retained=Counter(label[good].tolist()))
            samples.append((source["train_calls"][ix, 0][good], source["train_features"][ix][good], label[good]))
    base, x, label = [np.concatenate(arrays) for arrays in zip(*samples)]
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .05)
    weights = np.zeros(len(label))
    for k, share in ((0, .4), (1, .4), (2, .2)):
        mask = label == k
        assert mask.any()
        weights[mask] = share / mask.sum()
    target = label == 1
    records = {}
    parameters = dict(mean=mean, scale=scale)
    for arm, indices in FEATURES.items():
        covariates = standardize(x, mean, scale)[:, indices]
        objective = lambda w: objective_value(w, covariates, base, target, weights)
        zero = np.zeros(len(indices))
        result = minimize(objective, zero, jac=True, method="L-BFGS-B",
                          options=dict(maxiter=300, ftol=1e-12, gtol=1e-10))
        assert result.success and result.fun < objective(zero)[0]
        parameters[arm] = result.x
        records[arm] = dict(steps=int(result.nit), initial_loss=float(objective(zero)[0]),
                            final_loss=float(result.fun), parameters=len(indices))
    np.savez(data / HERE.name / "linear.npz", **parameters)
    put("training.json", dict(dates=counts, fits=records, near_cells=len(NEAR), far_cells=len(FAR),
                              retained=len(x), bounded_change_logit=MAX_CHANGE, penalty=PENALTY))


def standardize(x, mean, scale):
    return ((x - mean) / scale).clip(-4, 4)


def objective_value(w, x, base, target, weights):
    gain = np.tanh(x @ w)
    z = base + MAX_CHANGE * gain
    risk = (np.logaddexp(0, z) - target * z) @ weights
    grad = x.T @ (weights * (expit(z) - target) * MAX_CHANGE * (1 - gain ** 2))
    return risk + .5 * PENALTY * (w @ w), grad + PENALTY * w


def apply(day, data):
    path = data / HERE.name
    with np.load(path / f"{day}_features.npz") as source, np.load(path / "linear.npz") as model:
        for scope in (("full",) if day in prior.EARLY else ("full", "sub")):
            x = standardize(source[f"{scope}_features"], model["mean"], model["scale"])
            mask = source[f"{scope}_valid"]
            base = source[f"{scope}_calls"]
            scores = {"ordinary": base}
            for method, features in FEATURES.items():
                values = base[:, 0].copy()
                values[mask] += MAX_CHANGE * np.tanh(x[mask][:, features] @ model[method])
                assert np.array_equal(values[~mask], base[~mask, 0])
                order = np.argsort(-values, kind="stable")
                scores[method] = np.column_stack((values[order], base[order, 1:]))
                assert np.array_equal(scores[method][np.argsort(order), 1:], base[:, 1:])
            suffix = "" if scope == "full" else "_sub"
            np.savez_compressed(path / f"{day}{suffix}_calls.npz", **scores)
    put(f"scan_{day}.json", prior.get(PREVIOUS / f"scan_{day}.json"))


def put(name, data):
    prior.put(name, data)


def run(stage, data):
    (data / HERE.name).mkdir(exist_ok=True)
    prior.HERE = SCORE.HERE = HERE
    if stage == "july":
        for day in prior.EARLY:
            extract(day, data)
        training(data)
        for day in prior.EARLY:
            apply(day, data)
        SCORE.calibrate(data)
    else:
        lock = HERE / "thresholds.json"
        digest = hashlib.sha256(lock.read_bytes()).digest()
        assert prior.get(lock)["ships"] == 88
        for day in prior.LATER:
            extract(day, data)
            apply(day, data)
        SCORE.evaluate(data)
        assert hashlib.sha256(lock.read_bytes()).digest() == digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("july", "later"))
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    run(args.stage, args.data)
