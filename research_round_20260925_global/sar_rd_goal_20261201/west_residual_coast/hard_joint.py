"""Evaluate the pre-fixed combination of deep mapped land and two-date history."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from workpoints import EARLY, EXPECTED_TRAIN_AND_LOCK, HERE, MODES, audit, earlier_score
from workpoints import adjust, evidence, references, replay, rule_set, save, sphere, two_dates

ARM = "history_and_land_60m"


def lock(data, project, output):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    parent = audit.ordinary(HERE / "lock.json")
    current = audit.read(parent)
    n, area = EXPECTED_TRAIN_AND_LOCK
    basin = {}
    for day in EARLY:
        info = evidence(data, day, "full", current["optical_annual_enabled"])
        events, grid = references(project, data, day)
        xyz = sphere(info["calls"], grid)
        history = two_dates(project, xyz)
        lookup = dict(zip(map(tuple, info["calls"][:, 1:]), xyz, strict=True))
        rows = adjust(info, rule_set(info, current["optical_annual_enabled"]), history, ARM, 0.)
        basin[day], merged = mark_scene(events, [(float(s), lookup[r, c], 0) for s, r, c in rows])
        assert merged == 0 and len(basin[day]) == len(rows)
    points = earlier_score.summarize(basin, n, area)
    methods = {k: current["locks"][k] for k in ("original", "history", "land_60m")}
    methods[ARM] = {m: dict(strength=0., point=earlier_score.snapshot(basin, points[m], n, area)) for m in MODES}
    save(output, dict(optical_annual_enabled=current["optical_annual_enabled"], locks=methods,
                      late_labels_before_freeze=False, parent_lock_sha256=sha256(parent.read_bytes()).hexdigest()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "replay", "verify"))
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    a = parser.parse_args()
    source, result = HERE / "joint_lock.json", HERE / "joint_results.json"
    if a.phase == "calibrate":
        lock(a.data, a.project, source)
    elif a.phase == "replay":
        replay(a.data, a.project, source, result)
    else:
        with TemporaryDirectory(prefix="rd_coast_combo_") as temporary:
            x, y = [Path(temporary) / p.name for p in (source, result)]
            lock(a.data, a.project, x)
            replay(a.data, a.project, x, y)
            assert source.read_bytes() == x.read_bytes() and result.read_bytes() == y.read_bytes()
