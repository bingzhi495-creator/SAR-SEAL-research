"""Test fixed pre/post frame time erosion calculations."""
from pathlib import Path
import runpy
s=runpy.run_path(str(Path(__file__).with_name("probe.py")))
bracket=s["bracket"]
a=bracket(18,27,22.298727,22.326798)
assert abs(a["symmetric_exposure_error_limit_seconds"]-4.298727)<1e-9
assert abs(a["max_nearest_nominal_gap_seconds"]-4.326798)<1e-9
assert bracket(0,1,.2,.25)["max_nearest_nominal_gap_seconds"]==.25
