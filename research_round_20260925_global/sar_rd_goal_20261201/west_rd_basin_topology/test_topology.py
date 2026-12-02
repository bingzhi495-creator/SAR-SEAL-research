"""Independent small checks for the retained-center component and shuffled shells."""

from collections import deque
import unittest

import numpy as np

from topology import DISK, DROPS, RADIUS_CELLS, SIDE, read, radial_shuffle, summarize


def reference(crop):
    r = RADIUS_CELLS
    out = []
    for drop in DROPS:
        eligible = np.isfinite(crop) & (crop >= crop[r, r] - drop)
        seen = {(r, r)}
        active = deque(seen)
        while active:
            y, x = active.popleft()
            for cy, cx in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
                point = cy, cx
                if 0 <= cy < SIDE and 0 <= cx < SIDE and eligible[point] and point not in seen:
                    seen.add(point)
                    active.append(point)
        out.append(len(seen) / int(eligible.sum()))
        out.append(max(np.hypot(y-r, x-r) for y, x in seen) / r)
    return out


class TestBasin(unittest.TestCase):
    def test_exact_shell_permutations_and_independent_component(self):
        q = np.random.default_rng(76)
        crops = q.normal(0., .8, (9, SIDE, SIDE)).astype(np.float32)
        partial = q.random(crops.shape) <= .15
        crops[~DISK[None, :, :] | partial] = np.nan
        crops[:, RADIUS_CELLS, RADIUS_CELLS] = .9
        positions = np.arange(18).reshape(9, 2)
        observed = read(crops, positions, "20200724")
        assert observed["ready"].all()
        for index, candidate in enumerate(crops):
            np.testing.assert_allclose(observed["values"][index, 0], reference(candidate),
                                       atol=5e-8)
        seeds = (271, 619)
        for col, seed in enumerate(seeds, 1):
            perm = radial_shuffle(crops, positions, "20200724", seed)
            np.testing.assert_array_equal(perm, radial_shuffle(crops, positions, "20200724", seed))
            np.testing.assert_array_equal(np.isfinite(perm), np.isfinite(crops))
            np.testing.assert_array_equal(perm[:, RADIUS_CELLS, RADIUS_CELLS], crops[:, RADIUS_CELLS, RADIUS_CELLS])
            np.testing.assert_allclose(observed["values"][:, col], np.array([reference(x) for x in perm]),
                                       atol=5e-8)

    def test_no_diagonal_leak_or_cross_candidate(self):
        r = RADIUS_CELLS
        cols = np.full((2, SIDE, SIDE), np.nan)
        cols[:, r, r] = 4.
        cols[0, r+1, r+1], cols[0, r+1, r+2] = 4., 4.
        cols[1, r, r+1], cols[1, r, r+2] = 4., 4.
        array = summarize(cols)
        np.testing.assert_allclose(array[0, 0::2], 1./3.)
        np.testing.assert_array_equal(array[1, 0::2], 1.)
        np.testing.assert_allclose(array[1, 1::2], 2./r)


if __name__ == "__main__":
    unittest.main()
