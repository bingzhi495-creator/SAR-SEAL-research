"""Scan one-sided dark strips in measured, candidate-local GRD power."""
import numpy as np

BRANCHES = ("anchored", "east", "west")
DIRECTIONS = 24
FLANK_M = 60.
STEP_M = 20.
DISTANCES_M = np.arange(120., 401., 40.)
SHIFTS_M = np.array([[0., 0.], [120., 0.], [-120., 0.]])
FIELDS = ("dark_vv", "dark_joint")


def sampling(base_offsets):
    angle = np.arange(DIRECTIONS) * (2. * np.pi / DIRECTIONS)
    ray = np.column_stack((np.cos(angle), np.sin(angle)))
    normal = ray[:, [1, 0]] * [-1., 1.]
    center = ray[:, None, :] * DISTANCES_M[None, :, None]
    flanks = normal[:, None, None, :] * np.array([0., FLANK_M, -FLANK_M])[None, None, :, None]
    points = center[:, :, None, :] + flanks
    points = points[None] + SHIFTS_M[:, None, None, None, :]
    points = np.rint(points / STEP_M) * STEP_M
    offsets = list(map(tuple, base_offsets))
    by_point = {key: i for i, key in enumerate(offsets)}
    indices = []
    for xy in map(tuple, points.reshape(-1, 2)):
        if xy not in by_point:
            by_point[xy] = len(offsets)
            offsets.append(xy)
        indices.append(by_point[xy])
    return np.asarray(offsets), np.asarray(indices).reshape(points.shape[:-1])


def strip(vv, vh, lookup):
    """Use identical finite sites for the original and both displaced candidates."""
    vv, vh = (field[:, lookup] for field in (vv, vh))
    valid = (np.isfinite(vv) & np.isfinite(vh)).all(axis=-1).all(axis=1, keepdims=True)
    # A ray and its opposite must use the same distances in all controls.
    valid &= np.roll(valid, DIRECTIONS // 2, axis=2)
    nearby = slice(0, len(DISTANCES_M) // 2)
    far = slice(nearby.stop, None)

    def contrasts(power):
        return .5 * (power[..., 1] + power[..., 2]) - power[..., 0]

    def mean(array, part):
        use = valid[..., part]
        n = use.sum(axis=-1)
        data = np.where(use, array[..., part], 0.).sum(axis=-1)
        return np.divide(data, n, out=np.zeros_like(data), where=n > 0)

    enough = (valid[..., nearby].sum(axis=-1) >= 3) & (valid[..., far].sum(axis=-1) >= 3)
    usable = enough[:, 0].sum(axis=-1) >= DIRECTIONS * .75
    data = {}
    for name, contrast in zip(FIELDS, (contrasts(vv), np.minimum(contrasts(vv), contrasts(vh))), strict=True):
        strength = np.maximum(0., np.minimum(mean(contrast, nearby), mean(contrast, far)))
        asymmetry = strength - np.roll(strength, DIRECTIONS // 2, axis=2)
        maximum = np.where(enough, asymmetry, -np.inf).max(axis=-1)
        for branch, values in zip(BRANCHES, maximum.T, strict=True):
            data[f"{branch}_{name}"] = np.where(usable, values, np.nan)
    data["wake_ready"] = usable
    return data
