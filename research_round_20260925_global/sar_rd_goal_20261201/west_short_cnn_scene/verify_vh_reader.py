"""Verify actual VH tensor admission against existing independent counts."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np

from vh_reader import DATES, HERE, PUBLIC, measure, support_only


def verify(project, data):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    reference_path = PUBLIC / "west_short_vh_support/results.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    assert tuple(r.wind["EARLY"]) + tuple(r.wind["LATE"]) == DATES
    report = {}
    for day in DATES:
        scopes = ("full",) if day in DATES[:2] else tuple(r.engine.SCOPES)
        original = {scope: r.engine.original(data, day, scope) for scope in scopes}
        points, inv = np.unique(np.vstack([a[:, 1:] for a in original.values()]),
                                axis=0, return_inverse=True)
        cube = measure(r, project, data, day, points)
        ready = np.isfinite(cube).all(axis=(1, 2))
        assert cube.shape == (len(points), 64, 17) and cube.dtype == np.float32
        assert np.isnan(cube[~ready]).all()
        assert np.all((cube[ready] >= -1) & (cube[ready] <= 1))
        sample = np.unique(np.linspace(0, len(points) - 1, 16, dtype=int))
        subset = measure(r, project, data, day, points, indices=sample)
        np.testing.assert_array_equal(subset, cube[sample])
        np.testing.assert_array_equal(support_only(r, project, data, day, points, indices=sample), ready[sample])
        long_ready = support_only(r, project, data, day, points, pulses=128, columns=33)
        index, by_scope = 0, {}
        for scope, calls in original.items():
            selection = inv[index:index+len(calls)]
            rows = ready[selection]
            broad = long_ready[selection]
            high = calls[:, 0] >= r.CUT
            expected = reference["by_day"][day][scope]["window"]
            actual = {}
            for name, accepted in (("64x17", rows), ("128x33", broad)):
                metrics = dict(admitted=int(accepted.sum()), admitted_original_high=int((accepted & high).sum()))
                prior = expected[name]["finite_nonzero"]
                assert metrics == dict(admitted=prior["proposals"],
                                       admitted_original_high=prior["original_high_proposals"])
                actual[name] = metrics
            by_scope[scope] = actual
            index += len(calls)
        report[day] = dict(unique_proposals=len(points), scopes=by_scope, subset_exact=len(sample))
        print(day, by_scope["full"], flush=True)
    return dict(days=report, ordinary_support_receipt_sha256=sha256(reference_path.read_bytes()).hexdigest(),
                whole_cube_saved=False, per_object_outputs=False, references_loaded=False,
                formal_confirmation_scored=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    report = verify(args.project,args.data)
    (HERE/"reader_verification.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",encoding="utf-8")

