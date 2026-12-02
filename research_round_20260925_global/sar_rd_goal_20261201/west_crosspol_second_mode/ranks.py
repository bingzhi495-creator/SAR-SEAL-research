"""Cross-validated complex range covariance shared across two receive channels."""

import numpy as np


def cross(x, y):
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("Expected two observed pulse-by-range vectors on the same support")
    total = np.linalg.norm(x) * np.linalg.norm(y)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Both channels need finite nonzero energy")
    return x.conj().T @ y / total


def split_metrics(a1, b1, a2, b2):
    train, test = cross(a1, b1), cross(a2, b2)
    if train.shape != test.shape:
        raise ValueError("Range support must match across halves")
    u, singular, vh = np.linalg.svd(train, full_matrices=False)
    first = np.outer(u[:, 0], vh[0])
    second = np.outer(u[:, 1], vh[1])
    rank_one = singular[0] * first
    rank_two = rank_one + singular[1] * second
    diagonal = np.diag(np.diag(train))
    test_power = np.vdot(test, test).real
    if test_power <= 1.e-18:
        raise ValueError("Held-out cross matrix has insufficient normalization energy")

    def mse(prediction):
        residual = test - prediction
        return np.vdot(residual, residual).real / test_power

    first_error = mse(rank_one)
    return {
        "train_first_singular": float(singular[0]),
        "train_second_singular": float(singular[1]),
        "tested_first_real": float(np.vdot(first, test).real),
        "tested_second_real": float(np.vdot(second, test).real),
        "rank2_over_rank1_gain": float(first_error - mse(rank_two)),
        "rank2_over_same_range_diagonal_gain": float(mse(diagonal) - mse(rank_two)),
    }


def arms(vv, vh, seed):
    if vv.shape != (128, 9) or vh.shape != vv.shape:
        raise ValueError("Expected 128 × 9 common native observations")
    va, vb = vv[:64], vv[64:]
    ha, hb = vh[:64], vh[64:]
    phase = np.exp(2j * np.pi * np.random.default_rng(seed).random((128, 1)))
    scrambled = vh * phase
    np.testing.assert_allclose(scrambled.conj().T @ scrambled, vh.conj().T @ vh,
                               rtol=1.e-12, atol=1.e-12 * np.linalg.norm(vh)**2)
    controls = {
        "actual": (ha, hb),
        "shift_vh": (np.roll(ha, 17, axis=0), np.roll(hb, 17, axis=0)),
        "scramble_vh": (scrambled[:64], scrambled[64:]),
    }
    return {name: (split_metrics(va, a, vb, b), split_metrics(vb, b, va, a))
            for name, (a, b) in controls.items()}
