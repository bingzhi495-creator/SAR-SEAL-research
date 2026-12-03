"""Checks on phase correspondence and the brightness-preserving null."""
import numpy as np
from phase_features import RING, spectrum, scramble, assemble


def run():
    rng = np.random.default_rng(37)
    x = rng.normal(size=(8, 2, 5, 5))
    x[:, 1] = 1.7 * x[:, 0] + 12.
    mask = np.ones((len(x), 5, 5), dtype=bool)
    mask[0, 0, 0] = False
    features = assemble(np.arange(len(x)), x, mask)
    np.testing.assert_allclose(features["registered"][1][:, -3:], 1., atol=1e-10)
    assert np.mean(features["shuffled"][1][:, -3:]) < .65
    x[:, :, 2, 2] = 800.
    np.testing.assert_allclose(assemble(np.arange(len(x)), x, mask)["registered"][1][:, -3:], 1.)
    moved = scramble(x, mask, 53019)
    for r in (0, 1, 2):
        membership = mask & (RING == r)
        np.testing.assert_array_equal(np.sort(np.where(membership, x[:, 1], 0.).reshape(len(x), -1), axis=1),
                                      np.sort(np.where(membership, moved[:, 1], 0.).reshape(len(x), -1), axis=1))
    mask[1] = False
    mask[1, 2, 2] = True
    assert not assemble(np.arange(len(x)), x, mask)["registered"][0][1]
    for rings in (1, 2):
        level = (RING == rings)[None, None]
        np.testing.assert_allclose(spectrum(x + level * 7., mask), spectrum(x, mask), atol=5e-13)
    print("Equal-scale affine gain, center exclusion, disjoint rings, missing support, and paired shuffle passed.")


if __name__ == "__main__":
    run()

