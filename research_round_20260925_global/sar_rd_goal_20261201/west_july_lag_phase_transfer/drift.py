"""Half-to-half prediction of the ordered adjacent-pulse phase increments."""
import numpy as np

SLOPES = .0025 * np.r_[0, np.column_stack((np.arange(1, 11), -np.arange(1, 11))).ravel()]
PHASE = np.exp(-1j * (np.arange(32)[:, None] - 15.5) * SLOPES)


def shuffle(tokens, rng):
    indices = np.concatenate((rng.permutation(16), 16 + rng.permutation(16)))
    return tokens[indices]


def compare(q):
    if q.shape != (32, 2) or not np.isfinite(q).all():
        raise ValueError("Expected two complex adjacent-pulse tracks of length 32")
    halves = slice(0, 16), slice(16, 32)
    scores = []
    for test, train in (halves, halves[::-1]):
        total = PHASE[train].T @ q[train]
        choices = np.stack((np.zeros(2, dtype=int), np.abs(total).argmax(axis=0)))
        base = total[choices, np.arange(2)]
        unit = np.divide(base, abs(base), out=np.zeros_like(base), where=abs(base) > 1.e-12)
        heldout = PHASE[test].T @ q[test]
        along = (unit.conj() * heldout[choices, np.arange(2)]).real
        denom = abs(q[test]).sum(axis=0)
        scores.append(np.divide(along, denom, out=np.zeros_like(along), where=denom > 1.e-12))
    stationary, drift = np.mean(scores, axis=0)
    return stationary, float((drift - stationary).mean())


def candidate(tokens, index):
    def model(x):
        q = x[:, (1, 4)] + 1j * x[:, (2, 5)]
        return compare(q.astype(np.complex128))

    power = 10 * tokens[:, (0, 3)].astype(float).mean(axis=0)
    stationary, real = model(tokens)
    shuffled = [model(shuffle(tokens, np.random.default_rng([seed, int(index)])))
                for seed in (613, 857)]
    for stable, _ in shuffled:
        np.testing.assert_allclose(stable, stationary, atol=1.e-12, rtol=0)
    return power, stationary, np.asarray([real, *(v for _, v in shuffled)])
