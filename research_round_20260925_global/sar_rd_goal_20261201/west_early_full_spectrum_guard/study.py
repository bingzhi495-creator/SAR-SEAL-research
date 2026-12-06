"""Transport the locked full spectrum and ridge gates to early registered windows."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / "west_early_native_guard_ridge"
FULL = ROOT / "west_adaptive_full_spectrum_guard"
RIDGE = ROOT / "west_adaptive_guard_ridge_prediction"
ARMS = ("full_spectrum", "peak_distance", "ridge", "either", "both")
EXPECTED = dict(full_spectrum=.94, peak_distance=.85, ridge=.70, either=.50, both=.50)


def main():
    base = SimpleNamespace(**runpy.run_path(str(BASE / "study.py")))
    full = SimpleNamespace(**runpy.run_path(str(FULL / "study.py")))
    ridge = SimpleNamespace(**runpy.run_path(str(RIDGE / "study.py")))
    full_lock = json.loads((FULL / "lock.json").read_bytes())["selected"]
    if full_lock != dict(full_spectrum="0.94", peak_distance="0.85", same_half=None, shifted_template=None):
        raise ValueError("Published full-spectrum lock changed")
    if json.loads((RIDGE / "lock.json").read_bytes())["selected"]["sloped"] != "0.7":
        raise ValueError("Published original ridge lock changed")

    def measure(wave, *unused):
        if not len(wave):
            return np.empty((0, len(ARMS)))
        powers = full.shape_scores(wave)
        old = ridge.measure(wave)[:, 0]
        hit = old > EXPECTED["ridge"]
        new = powers[:, 2] > EXPECTED["full_spectrum"]
        return np.column_stack((powers[:, 2], powers[:, 1], old, hit | new, hit & new))

    load_original = runpy.run_path

    def load(name, *args, **kwargs):
        if Path(name) == FULL / "study.py":
            return dict(ARMS=ARMS, measure=measure)
        return load_original(name, *args, **kwargs)

    # Reuse its ordinary roster and reader. The adapter presents the already
    # checked fixed composite rules as the five columns read by that runner.
    def loads(raw):
        value = json.loads(raw)
        return dict(value, selected=EXPECTED) if value.get("selected") == full_lock else value

    with patch.dict(base.run.__globals__, dict(
        HERE=HERE, INHERITED=FULL, EXPECTED=EXPECTED, runpy=SimpleNamespace(run_path=load),
        json=SimpleNamespace(loads=loads, dumps=json.dumps),
    )):
        base.main()
        current = json.loads((HERE / "results.json").read_bytes())["scope"]
        previous = json.loads((BASE / "results.json").read_bytes())["scope"]
        for day, row in current.items():
            if row["observed"] != previous[day]["observed"] or (
                row["excluded_by_frozen_gates"]["ridge"] != previous[day]["excluded_by_frozen_gates"]["sloped"]
            ):
                raise ValueError("The published early roster base changed")


if __name__ == "__main__":
    main()
