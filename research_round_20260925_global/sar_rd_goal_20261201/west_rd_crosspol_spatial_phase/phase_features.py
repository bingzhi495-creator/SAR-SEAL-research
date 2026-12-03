"""Read matched spatial cross spectrum in two already measured RD power maps."""
import numpy as np

SIDE = 5
RING = np.max(np.abs(np.indices((SIDE, SIDE)) - 2), axis=0)
FREQ = np.hypot.outer(np.fft.fftfreq(SIDE), np.fft.fftfreq(SIDE))
BANDS = tuple((FREQ > lo) & (FREQ <= hi) for lo, hi in ((0., .3), (.3, .45), (.45, .6)))


def spectrum(x, mask):
    centered = np.zeros_like(x, dtype=float)
    for radius in (1, 2):
        active = mask & (RING == radius)
        count = np.maximum(active.sum(axis=(1, 2)), 1)
        mean = np.where(active[:, None], x, 0.).sum(axis=(2, 3)) / count[:, None]
        centered += np.where(active[:, None], x - mean[:, :, None, None], 0.)
    return np.fft.fft2(centered, axes=(-2, -1))


def scramble(x, mask, seed):
    """Move VV power only within observed cells of each annulus."""
    vv = x[:, 1].reshape(-1, SIDE**2)
    flat = (mask & (RING != 0)).reshape(-1, SIDE**2)
    target = vv.copy()
    rng = np.random.default_rng(seed)
    for radius in (1, 2):
        members = np.flatnonzero(RING.ravel() == radius)
        available = flat[:, members]
        order = np.argsort(rng.random(available.shape) + 2 * ~available, axis=1)
        permutation = np.argsort(~available, axis=1, kind="stable")
        a = np.take_along_axis(vv[:, members], order, axis=1)
        inverse = np.argsort(permutation, axis=1)
        target[:, members] = np.where(available, np.take_along_axis(a, inverse, axis=1), vv[:, members])
    result = x.copy()
    result[:, 1] = target.reshape(-1, SIDE, SIDE)
    return result


def cross_phase(s):
    a = s[:, 0] * s[:, 1].conj()
    norm = abs(a)
    scale = np.maximum(norm.max(axis=(1, 2)) * 1e-10, 1e-20)
    keep = norm > scale[:, None, None]
    unit = np.divide(a.real, norm, out=np.zeros_like(a.real), where=keep)
    return np.column_stack([unit[:, band].sum(axis=1) / np.maximum(keep[:, band].sum(axis=1), 1) for band in BANDS])


def assemble(raw, patch, mask):
    background = mask & (RING != 0)
    sums = np.where(background[:, None], patch, 0.).sum(axis=(2, 3))
    counts = background.sum(axis=(1, 2))
    contrast = patch[:, :, 2, 2] - sums / np.maximum(counts[:, None], 1)
    base = np.column_stack((raw, counts, contrast))
    s = spectrum(patch, mask)
    powers = abs(s)**2
    total = powers.sum(axis=(2, 3))
    enough = mask[:, 2, 2] & ((mask & (RING == 1)).sum(axis=(1, 2)) >= 3)
    enough &= ((mask & (RING == 2)).sum(axis=(1, 2)) >= 5) & (total.min(axis=1) > 1e-10)
    fraction = powers / np.maximum(total[:, :, None, None], 1e-20)
    shared = np.sqrt(fraction[:, 0] * fraction[:, 1])
    marginal = np.column_stack([shared[:, b].sum(axis=1) for b in BANDS])
    null = np.mean([cross_phase(spectrum(scramble(patch, mask, seed), mask))
                    for seed in (53019, 12071, 81973)], axis=0)
    return {"marginal": (enough, np.column_stack((base, marginal))),
            "registered": (enough, np.column_stack((base, cross_phase(s)))),
            "shuffled": (enough, np.column_stack((base, null)))}

