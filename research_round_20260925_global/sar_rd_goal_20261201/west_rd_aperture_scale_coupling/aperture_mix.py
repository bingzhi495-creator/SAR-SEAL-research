"""Fixed-aperture features and equal-size spatial/pulse interaction controls."""

import numpy as np

RD_CUT = -2.3752784729003906
ARMS = ("local", "additive", "coupled", "offset", "wrong_object")
WIDTHS = (0., .5, 1., 2.)


def designs(local, spectrum):
    """Use actual normalized spectral shares and retain common main effects."""
    assert local.shape[1] == 7 and spectrum.shape == (len(local), 4, 4)
    z = np.tanh((local[:, 0] - RD_CUT) / 2.)
    joint, change_scale, compact, polar = np.tanh(local[:, 2:6] / 4.).T
    common = np.column_stack((np.ones(len(z)), z, z * z,
                              joint, change_scale, compact, polar))
    short = 2. * spectrum[:, 0] - 1.
    delta = np.tanh(4. * (spectrum[:, 2] - spectrum[:, 0]))
    wrong_freq = np.tanh(4. * (spectrum[:, 3] - spectrum[:, 0]))
    controls = np.column_stack((z * joint, z * change_scale, z * compact, z * polar))
    product_local = np.column_stack((change_scale, compact, change_scale, compact))
    shared = np.column_stack((common, short, delta))
    local_angles = np.column_stack((joint**2, change_scale**2, compact**2, polar**2,
                                    joint * compact, joint * polar, compact * polar, change_scale * polar))
    return {
        "local": np.column_stack((common, local_angles, controls)),
        "additive": np.column_stack((shared, controls)),
        "coupled": np.column_stack((shared, product_local * delta)),
        "offset": np.column_stack((shared, product_local * wrong_freq)),
    }


def swap(rows, available, original_scores, day):
    answer = rows.copy()
    bins = np.floor(original_scores / .5).astype(int)
    for key in np.unique(bins[available]):
        group = np.flatnonzero(available & (bins == key))
        rng = np.random.default_rng(np.random.SeedSequence([71023, int(day), int(key) % 2**32]))
        ordering = rng.permutation(group)
        answer[ordering] = rows[np.roll(ordering, len(group)//2)]
    return answer


def correction(calls, usable, x, w, width):
    edited = calls.copy()
    if width:
        edited[usable, 0] += width * np.tanh(.5 * (x[usable] @ w))
    return edited

