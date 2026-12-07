"""Synthetic check of the contiguous aperture and centre selection rule."""
from pathlib import Path
import numpy as np
import runpy

mod = runpy.run_path(str(Path(__file__).with_name("study.py")))
a = np.zeros(100, dtype=bool)
a[4:36] = True
a[47:84] = True
assert mod["longest_run"](a) == (47,84)
assert mod["longest_run"](np.zeros(100,dtype=bool)) is None
a[:] = False
a[0:3] = a[97:100] = True
assert mod["longest_run"](a) == (0,3)
