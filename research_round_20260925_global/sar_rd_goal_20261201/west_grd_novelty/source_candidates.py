"""Use only the original development proposal geocoders during raw measurement."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_seed_consensus"))
from early_reference import SCENE_FILES, read, recover_grid
sys.path.insert(0, str(PUBLIC / "range_band_randomized_control"))
import audit


def original(data, day, scope):
    suffix = "" if scope == "full" else "_sub"
    path = audit.ordinary(data / "paired_dense_teacher" / f"{day}{suffix}_calls.npz")
    with np.load(path, allow_pickle=False) as bank:
        return bank["ordinary"]


def candidates(data, project, day, scope):
    calls = original(data, day, scope)
    if day in SCENE_FILES:
        product = read(project / SCENE_FILES[day])["product"]
        grid = recover_grid(project, data, day, product)
        return calls, grid.zone, grid.origin
    base = calls if scope == "full" else original(data, day, "full")
    return calls, 31, audit.origin(data, day, base)

