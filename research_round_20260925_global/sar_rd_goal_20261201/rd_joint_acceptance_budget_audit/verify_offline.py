"""Check confidence integer boundaries without touching scientific or external payloads."""
from math import log
from pathlib import Path
import runpy
f=runpy.run_path(str(Path(__file__).with_name("audit.py")))
assert abs(f["expected_poisson_upper"](0)+log(.05))<1e-11
assert abs(f["expected_poisson_upper"](1)-4.74386451839)<1e-10
assert f["allowed_false_alarms"](132,3207.8956)==3
assert f["allowed_false_alarms"](17,6400)==1
assert abs(f["exact_lower_rate"](10,10)-.05**.1)<1e-12
