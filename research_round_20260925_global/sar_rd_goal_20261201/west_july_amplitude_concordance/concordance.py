"""Local residual rank concordance and marginal-preserving slow-time controls."""
import numpy as np
from scipy.stats import rankdata

TIME = np.arange(8) - 3.5
LAGS = np.arange(8)[:, None]
INDICES = (np.arange(8)[None, :] - LAGS) % 8


def ranks_after_projection(power_ratio, q, stationary):
    target = rankdata(power_ratio) - 4.5
    phase = (q * stationary.conj()).real
    nuisance = np.column_stack((TIME, np.abs(q), phase))
    nuisance -= nuisance.mean(axis=0)
    scale = np.linalg.norm(nuisance, axis=0)
    nuisance = np.divide(nuisance, scale, out=np.zeros_like(nuisance), where=scale > 1.e-12)
    fitted = nuisance @ np.linalg.lstsq(nuisance, target, rcond=1.e-8)[0]
    residual = target - fitted
    np.testing.assert_allclose(nuisance.T @ residual, 0, atol=1.e-6)
    return residual - residual.mean()


def compare(tokens):
    """Return observed and fixed -2/+2 lag comparisons on identical valid blocks."""
    if tokens.shape != (32, 6) or not np.isfinite(tokens).all():
        raise ValueError("Expected 32 jointly measurable six-component pulse pairs")
    x = tokens[:, (0, 3)].astype(float)
    q = tokens[:, (1, 4)].astype(float) + 1j * tokens[:, (2, 5)].astype(float)
    totals = q.reshape(2, 16, 2).sum(axis=1)
    unit = np.divide(totals, abs(totals), out=np.zeros_like(totals), where=abs(totals) > 1.e-12)
    scores = []
    for k in range(4):
        block = slice(8 * k, 8 * (k + 1))
        stationary = unit[1 - k // 2]
        a, b = (ranks_after_projection(x[block, i], q[block, i], stationary[i]) for i in range(2))
        scale = np.linalg.norm(a) * np.linalg.norm(b)
        if scale <= 1.e-12:
            continue
        all_shifts = b[INDICES] @ a / scale
        np.testing.assert_allclose(all_shifts.mean(), 0., atol=1.e-12)
        scores.append(all_shifts[[0, 6, 2]])
    if not scores:
        return np.full(3, np.nan), 0
    return np.mean(scores, axis=0), len(scores)
