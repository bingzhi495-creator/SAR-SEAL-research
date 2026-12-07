"""Offline interval and deterministic raw-header sample checks."""
from datetime import datetime
from pathlib import Path
import runpy

study = runpy.run_path(str(Path(__file__).with_name("study.py")))
choose = study["paired_sample_offsets"]
sample = choose(1409, 191)
assert sample[0] == -1 and sample[-1] == 1409
assert all(k in sample for k in (0,88,190,191,192,704,1408))
assert len(sample)==22 and len(set(sample))==22
assert choose(1409, 0)[:3] == [-1,0,1]
bound = study["nearest"]
assert bound([10,50,52,100], 51) == 1
assert bound([10,50,52,100], 52) == 2
assert bound([10,50,52,100], 101) == 3
