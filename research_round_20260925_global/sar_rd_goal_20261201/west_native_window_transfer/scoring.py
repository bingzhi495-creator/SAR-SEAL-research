"""Apply a bounded correction only where real observations are admitted."""
import numpy as np

AMPLITUDE = .5


def apply_penalty(calls, ready, p_ship):
    assert ready.shape == (len(calls),) and ready.dtype == bool
    assert p_ship.shape == (np.count_nonzero(ready),)
    assert np.isfinite(p_ship).all() and ((0 <= p_ship) & (p_ship <= 1)).all()
    output = calls.copy()
    output[ready, 0] -= AMPLITUDE * (1 - p_ship)
    assert np.all(output[:, 0] <= calls[:, 0])
    return output
