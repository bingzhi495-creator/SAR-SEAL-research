"""Check median fallback, shared inputs, and RMS-scale direction."""

import numpy as np
from centering import center, rms_shrink
from fixed_shrink import choose_early


def check():
    low = np.full(64, .5)
    high = np.full(64, -1.)
    old_only = np.array([.9, .8])
    raw = np.concatenate((low, high, old_only, [0.]))
    margin = np.r_[np.repeat(-.25, 64), np.repeat(.25, 64), [-.25, -.25, .25]]
    short = np.r_[np.ones(128, dtype=bool), [False, False, False]]
    old = np.r_[np.ones(130, dtype=bool), False]
    scope = dict(old=old, short=short, union=old | short)
    centered = center(raw[None], margin, scope, "score_support")[0]
    np.testing.assert_allclose(centered[:128], 0.)
    np.testing.assert_allclose(centered[128:], [.4, .3, 0.])
    out = rms_shrink(raw[None], centered[None], scope["union"])[0]
    assert (out[:-1] * raw[:-1] >= 0).all()
    np.testing.assert_allclose(np.linalg.norm(out), np.linalg.norm(centered))
    positive = np.full((2, len(raw)), .8)
    positive[:, -1] = 0.
    np.testing.assert_allclose(center(positive, margin, scope, "global"), 0.)


if __name__ == "__main__":
    check()
    def point(matched, extra):
        return dict(tp=matched, fp=extra, recall=matched/88, precision=matched/(matched+extra),
                    extra_per_1000_km2=extra/1.23)

    selected = choose_early({
        "baseline": {"ensemble": {"high": point(72, 800), "joint": point(8, 1)}},
        "times_one_eighth": {"ensemble": {"high": point(71, 700), "joint": point(9, 1)}},
        "times_one_quarter": {"ensemble": {"high": point(71, 700), "joint": point(10, 1)}},
        "union_physical": {"ensemble": {"high": point(70, 50), "joint": point(25, 2)}},
    })
    assert selected["high"]["factor"] == .125
    assert selected["joint"]["factor"] == .25

