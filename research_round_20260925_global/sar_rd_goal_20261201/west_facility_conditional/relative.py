"""Measure the direction of a dual-polarization RD footprint relative to a facility."""

import numpy as np


CHANNELS = ("vh", "vv", "both_agree")
GRID_ROW, GRID_COL = np.indices((5, 5))
ROW, COL = np.nonzero((GRID_ROW < 2) | ((GRID_ROW == 2) & (GRID_COL > 2)))
POSITIONS_EN = np.column_stack((COL - 2, 2 - ROW)).astype(float)
UNIT_EN = POSITIONS_EN / np.linalg.norm(POSITIONS_EN, axis=1)[:, None]


def features(patches, mask, offset_en):
    """Return signed VH, VV and agreed contrasts for actual and orthogonal directions.

    Patches are the normalized log powers in archived [VH,VV] order. Increasing
    column and decreasing row point east and north on the north-up UTM grid.
    Offset is facility minus candidate in projected metres. A zero or unavailable
    offset yields unsupported zero features. Both directions use the identical
    observed 90-degree closed subset and ignore the candidate's center pixel.
    """
    n = len(patches)
    if patches.shape != (n, 2, 5, 5) or mask.shape != (n, 5, 5) or mask.dtype != np.bool_:
        raise ValueError("Expected candidate-aligned (N,2,5,5) powers and boolean (N,5,5) support")
    if offset_en.shape != (n, 2):
        raise ValueError("Expected one east/north facility offset per candidate")

    closed = mask.copy()
    for turn in (1, 2, 3):
        closed &= np.rot90(mask, turn, axes=(1, 2))
    observed = closed[:, ROW, COL]
    pairs = observed.sum(axis=1)
    power = np.where(closed[:, None], patches, 0.)
    if not np.isfinite(power).all():
        raise ValueError("An observed paired RD cell contains non-finite power")
    difference = power[:, :, ROW, COL] - power[:, :, 4 - ROW, 4 - COL]
    brighter = np.minimum(np.maximum(difference[:, 0], 0.), np.maximum(difference[:, 1], 0.))
    darker = np.minimum(np.maximum(-difference[:, 0], 0.), np.maximum(-difference[:, 1], 0.))
    contrast = np.concatenate([difference, (brighter - darker)[:, None]], axis=1)

    norm = np.linalg.norm(offset_en, axis=1)
    supported = np.isfinite(norm) & (norm > 0.) & (pairs > 0)
    direction = np.zeros((n, 2))
    direction[supported] = offset_en[supported] / norm[supported, None]
    orthogonal = np.column_stack((-direction[:, 1], direction[:, 0]))
    relative = np.stack((direction, orthogonal), axis=1)
    cosine = relative @ UNIT_EN.T
    value = (cosine @ contrast.swapaxes(1, 2)) / np.maximum(pairs, 1)[:, None, None]
    return dict(toward=value[:, 0], orthogonal=value[:, 1], supported=supported, pairs=pairs)
