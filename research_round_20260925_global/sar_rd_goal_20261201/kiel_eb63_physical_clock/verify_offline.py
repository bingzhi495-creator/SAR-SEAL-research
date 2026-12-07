"""Offline regression for the public clock-admission interval semantics."""
import runpy
from datetime import datetime
from pathlib import Path

study = runpy.run_path(str(Path(__file__).with_name("study.py")))
parse = datetime.fromisoformat
exposure = parse("2026-07-02T17:00:22+00:00")
before = study["timing_comparison"](
    exposure, [parse("2026-07-02T17:00:21.120000+00:00"), parse("2026-07-02T17:00:21.940000+00:00")]
)
assert before["burn_in_label_inside"] is False
assert before["required_exposure_minus_burn_in_seconds"] == [-0.88, -0.06]
inside = study["timing_comparison"](
    exposure, [parse("2026-07-02T17:00:21.120000+00:00"), parse("2026-07-02T17:00:24.200000+00:00")]
)
assert inside["burn_in_label_inside"] is True
assert inside["required_exposure_minus_burn_in_seconds"] == [-0.88, 2.2]

# The labelled second at the time boundary is included exactly.
assert study["timing_comparison"](exposure, [exposure, exposure])["burn_in_label_inside"]
