"""Apply identical fallback and bounded auxiliary deductions to verified arrays."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "west_grd_polar_contrast"))
from extract_polar import ORIGINAL_HIGH, READ_FLOOR
from extract_current import audit, read_calls
from site_features import NAMES


def read_bank(data, project, day, scope):
    path = audit.ordinary(data / HERE.name / f"{day}_sites.npz")
    with np.load(path, allow_pickle=False) as bank:
        def get(k):
            return bank[f"{scope}_{k}"]

        calls, ready, current, current_peak = (get(k) for k in ("calls", "ready", "current_ready", "current_peak"))
        histories = {k: get(k) for k in NAMES}
        separation = get("site_separation_m")
    np.testing.assert_array_equal(calls, read_calls(data, project, day, scope)[0])
    assert (ready <= current).all() and np.all(calls[current, 0] >= READ_FLOOR)
    assert np.isfinite(current_peak[current]).all() and np.isnan(current_peak[~current]).all()
    base = np.where(current, np.clip((8. - current_peak) / 8., 0., 1.), 0.)
    table = dict(original=np.zeros(len(base)), base_current=base)
    for name, score in histories.items():
        assert np.isnan(score[~ready]).all() and np.isfinite(score[ready]).all()
        table[name] = np.where(ready, np.maximum(base, score), base)
        np.testing.assert_array_equal(table[name][~ready], base[~ready])
    high = calls[:, 0] >= ORIGINAL_HIGH
    support = dict(total=len(calls), current=int(current.sum()), paired=int(ready.sum()), high_count=int(high.sum()),
                   current_high=int(np.sum(high & current)), paired_high=int(np.sum(high & ready)),
                   nonoverlapping=int((separation > 80.).sum()))
    support["distinct_history_high"] = {
        name: int(np.sum(high & (score > base))) for name, score in histories.items()
    }
    return calls, table, support
