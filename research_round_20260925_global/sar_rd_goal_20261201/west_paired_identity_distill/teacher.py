"""Construct spatially cross-fitted same-pass SAR teacher residuals."""
from collections import defaultdict
from hashlib import sha256

import numpy as np

SHELL = np.maximum.outer(abs(np.arange(-4, 5)), abs(np.arange(-4, 5)))
INNER, RING = SHELL <= 1, SHELL >= 3


def conditional_permutation(grouping, seed):
    groups = defaultdict(list)
    for i, group in enumerate(grouping):
        groups[tuple(group)].append(i)
    result = np.full(len(grouping), -1, dtype=int)
    rng = np.random.default_rng(seed)
    for members in groups.values():
        if len(members) > 1:
            index = rng.permutation(members)
            result[index] = np.roll(index, 1)
    return result


def read_teacher(data, day, calls, scope, ordinary):
    path = ordinary(data / "west_paired_identity_distill" / f"{day}_patches.npz")
    with np.load(path, allow_pickle=False) as a:
        np.testing.assert_array_equal(a[f"{scope}_calls"], calls)
        focus, rd, mask = (a[f"{scope}_{name}"] for name in ("focus", "rd", "mask"))
    assert focus.shape == rd.shape == mask.shape == (len(calls), 9, 9)
    assert mask.dtype == bool and np.isfinite(focus[mask]).all() and np.isfinite(rd[mask]).all()
    support = mask[:, 4, 4] & (mask[:, INNER].sum(1) >= 5) & (mask[:, RING].sum(1) >= 12)
    m = mask[support]

    def contrast(values):
        v = values[support]
        central = np.where(m[:, INNER], v[:, INNER], -np.inf).max(1)
        ring = np.nanmedian(np.where(m[:, RING], v[:, RING], np.nan), axis=1)
        return central - ring

    y = contrast(focus).astype(float)
    rd_peak = contrast(rd)
    nuisance = np.column_stack([calls[support, 0], rd_peak, rd[support, 4, 4], m.sum((1, 2))])
    assert np.isfinite(nuisance).all() and np.isfinite(y).all()
    return support, nuisance, y


def spatial_folds(day, xy):
    tile = xy.astype(int) // 512
    return np.array([sha256(f"{day}/{r}/{c}/teacher".encode()).digest()[0] % 4 for r, c in tile])


def teacher_targets(data, day, calls, ordinary):
    support, nuisance, y = read_teacher(data, day, calls, "train", ordinary)
    fold = spatial_folds(day, calls[support, 1:])
    assert set(fold) == {0, 1, 2, 3}
    predicted = np.full(len(y), np.nan)
    for block in range(4):
        hold = fold == block
        train = ~hold
        moments = nuisance[train]
        z = (nuisance - moments.mean(0)) / np.maximum(moments.std(0), 1e-6)
        features = np.column_stack([np.ones(len(y)), z, z**2])
        X = features[train]
        ridge = np.diag([0.] + [.1] * (X.shape[1] - 1))
        weight = np.linalg.solve(X.T @ X / len(X) + ridge, X.T @ y[train] / len(X))
        predicted[hold] = features[hold] @ weight
    residual = y - predicted
    scale = residual.std()
    assert np.isfinite(residual).all() and scale > 0
    actual = np.clip(residual / scale, -3., 3.)
    q = [np.quantile(nuisance[:, k], np.arange(1, n) / n)
         for k, n in ((0, 4), (1, 3), (3, 2))]
    grouping = np.column_stack([np.searchsorted(v, nuisance[:, k], side="right")
                                for v, k in zip(q, (0, 1, 3), strict=True)])
    donors = conditional_permutation(grouping, int(day) + 233)
    taken = donors >= 0
    assert (donors[taken] != np.flatnonzero(taken)).all()
    np.testing.assert_array_equal(grouping[taken], grouping[donors[taken]])
    np.testing.assert_array_equal(np.sort(actual[taken]), np.sort(actual[donors[taken]]))
    result = dict(paired_count=int(support.sum()), common_for_true_and_sham=int(taken.sum()),
                  unsupported_count=int((~support).sum()), fold_sizes=np.bincount(fold).tolist(),
                  group_count=len(np.unique(grouping, axis=0)), retained_after_clip=int((abs(actual) < 3).sum()),
                  held_block_r2=float(1. - np.sum(residual**2) / np.sum((y - y.mean())**2)),
                  mean_teacher_contrast=float(y.mean()), residual_scale=float(scale))
    return np.flatnonzero(support)[taken], actual[taken], actual[donors[taken]], result
