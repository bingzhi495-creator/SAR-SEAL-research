"""Synthetic checks for held-out motion and one-to-one positive matching."""
import numpy as np

from rules import match_count, paired_scores


def test_no_shared_velocity_fit():
    scores = np.zeros((2, 7, 4))
    scores[0, 2] = [7., 8., 0., 0.]
    scores[1, 2] = [6., 1., 0., 0.]
    scores[1, 1] = [0., 7., 0., 0.]
    scores[0, 0, 2] = 4.
    scores[1, 0, 2] = 3.
    scores[0, 4, 3] = 10.
    scores[1, 4, 3] = 5.
    found, diagnostics = paired_scores(scores)
    expected = np.array([[0, 0, 3, 0], [6, 0.5, 3, 5], [0, 7, 3, 0]])
    np.testing.assert_allclose(found, expected)
    np.testing.assert_allclose(paired_scores(scores[::-1])[0], found)
    assert diagnostics["both_same_nonzero"] == 2


def test_reference_dedup():
    distances = np.array([[5., 9., 30.], [6., 20., 30.]])
    assert match_count(distances, 10.) == 2
    assert match_count(distances[:, :1], 10.) == 1
    assert match_count(distances[:, :0], 10.) == 0
    assert match_count(distances[:0], 10.) == 0


if __name__ == "__main__":
    test_no_shared_velocity_fit()
    test_reference_dedup()
    print("Held-out same vs reverse offsets, role swaps, and unique association passed")

