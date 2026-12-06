"""Synthetic check of equal-support real and reflected peak measurements."""

import runpy

import numpy as np

from study import PUBLIC, observations


def test_observations():
    prior = runpy.run_path(str(PUBLIC / "west_july_strict_repeat/measure_july.py"))
    inner, offsets = prior["repeat_offsets"]()
    a = np.flatnonzero((inner == [40, 0]).all(1))[0]
    b = np.flatnonzero((inner == [-40, 0]).all(1))[0]
    pair = np.zeros((2, 5, len(offsets)))
    pair[0, :, a] = 12
    pair[1, 0, a], pair[1, 1, b] = 11, 11
    pair[1, 2, a], pair[1, 3, a], pair[1, 4, a] = 7, np.nan, 14
    pair[0, 4, 0] = np.nan
    status, distinct = observations(pair, inner)
    expected = [[1, 1, 0], [1, 0, 1], [1, 0, 0], [0, 0, 0], [0, 0, 0]]
    np.testing.assert_array_equal(status, expected)
    assert distinct == 3
    pair[0] += 10
    pair[1] += 20
    np.testing.assert_array_equal(observations(pair, inner)[0], expected)


if __name__ == "__main__":
    test_observations()
