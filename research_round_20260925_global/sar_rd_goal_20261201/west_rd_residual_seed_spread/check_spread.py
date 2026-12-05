"""Verify equal residual energy, support and the placebo's permutation."""

import numpy as np
from spread import WEIGHT_READOUTS, permuted_weights


seeds = np.array([[.3, .2, .25, -.1, .3, 0.],
                  [.31, .9, .5, -.12, -.2, 0.],
                  [.32, .38, .2, -.11, -.07, 0.]])
raw = np.vstack((seeds.mean(axis=0), seeds))
margin = np.array([-.31, -.32, -.24, -.23, .15, 0.])
union = np.array([True, True, True, True, True, False])
supports = {"union": union, "short": union, "old": union}
w = np.array([.9, .6, .8, .7, .5])
moved = permuted_weights(w, margin[union], np.full(5, 3))
np.testing.assert_array_equal(moved, [.6, .9, .7, .8, .5])
for name, function in WEIGHT_READOUTS.items():
    delta, _ = function(raw, margin, supports)
    np.testing.assert_allclose(np.linalg.norm(delta, axis=1), np.linalg.norm(.25*raw, axis=1))
    assert (delta[:, -1] == 0).all() and (delta * raw >= 0).all()
lo = WEIGHT_READOUTS["seed_agreement"](raw, margin, supports)[0]
hi = WEIGHT_READOUTS["seed_disagreement"](raw, margin, supports)[0]
for delta, expected in ((lo, True), (hi, False)):
    assert bool(delta[0, 0]/raw[0, 0] > delta[0, 1]/raw[0, 1]) is expected

