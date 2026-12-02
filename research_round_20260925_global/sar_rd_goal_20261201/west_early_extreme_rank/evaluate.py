"""Lock the same July operating points and replay two complete later search areas."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np

from model import EARLY, PUBLIC, audit, fit, read_rd, scores
from inputs import references, sphere
from study import EXPECTED_TRAIN_AND_LOCK, RAW, SCOPES, STRICT, earlier_score, original, save, scene_for
from study import track_alerts, turnover

MODES = ("cal_strict", "cal_recall80")
DIAGNOSTICS = ("cal_recall80", "area", "area_precision90")


def point_value(point):
    return None if point is None else point["threshold"]


def calibrate(data, project, destination, expand, assembled=None):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    model, report = fit(data, project, expand) if assembled is None else assembled
    raw = {k: {} for k in ("original", *model[0])}
    n, area = EXPECTED_TRAIN_AND_LOCK
    references_by_day = {}
    for day in EARLY:
        events, grid = references(project, data, day)
        references_by_day[day] = dict(Counter(role for role, _ in events))
        calls, design = read_rd(data, day, "full")
        locations = sphere(calls, grid)
        for key, candidate in scores(model, calls, design).items():
            rows, merged = mark_scene(events, [(float(s), loc, 0)
                                                for s, loc in zip(candidate[:, 0], locations, strict=True)])
            assert not merged and len(rows) == len(calls)
            raw[key][day] = rows
    assert sum(role["ship"] for role in references_by_day.values()) == n

    def operating(conservative):
        out = {}
        for arm, values in raw.items():
            options = earlier_score.summarize(values, n, area, conservative=conservative)
            out[arm] = {key: earlier_score.snapshot(values, options[key], n, area,
                                                    conservative=conservative) for key in MODES}
        return out

    points = operating(False)
    original_points = audit.read(PUBLIC / "dense_polar_channels/calibration.json")["aligned"]["locked"]
    for name in MODES:
        for item in ("threshold", "breakdown"):
            assert points["original"][name][item] == original_points[name][item]
    save(destination, dict(training=report, early_ship_count=n, early_area_km2=area,
                           early_reference_roles=references_by_day, primary=points,
                           conservative=operating(True), original_early_thresholds_exact=True,
                           late_references_read_before_freeze=False, confirmation_scored=False))


def evaluate(data, project, source, destination, assembled=None):
    freeze = audit.ordinary(source).read_bytes()
    early = json.loads(freeze)
    model, checks = fit(data, project, early["training"]["trained_with_may"]) if assembled is None else assembled
    assert checks == early["training"] and not early["late_references_read_before_freeze"]
    origins = {day: audit.origin(data, day, original(data, day, "full")) for day in audit.DAYS}
    events = {day: audit.references(project, data, day, origin) for day, origin in origins.items()}
    all_regions = {}
    expected = audit.read(PUBLIC / "west_native_window_transfer/results.json")
    for scope, (area, ships) in SCOPES.items():
        scenes = {}
        marks = {k: {} for k in ("original", *model[0])}
        size = {k: {} for k in marks}
        for day in audit.DAYS:
            true = events[day][scope]
            calls, design = read_rd(data, day, scope)
            scene = scene_for(calls, true, origins[day])
            scenes[day] = scene
            for arm, after in scores(model, calls, design).items():
                np.testing.assert_array_equal(after[:, 1:], calls[:, 1:])
                marks[arm][day] = scene.mark(after)
                adjustments = after[:, 0] - calls[:, 0]
                size[arm][day] = np.quantile(adjustments, [0., .1, .5, .9, 1.]).tolist()
        assert sum(len(s.ship_ids) for s in scenes.values()) == ships
        _, raw_hits = track_alerts(marks["original"], scenes, RAW)
        area_methods = {}
        for arm, marked in marks.items():
            rows = {day: [entry[:2] for entry in marked[day]] for day in audit.DAYS}

            def working_points(group, conservative=False):
                return {m: earlier_score.snapshot(rows, point_value(group[arm][m]), ships, area,
                                                  conservative=conservative) for m in MODES}

            known = working_points(early["primary"])
            historical = earlier_score.summarize(rows, ships, area)
            retrospect = {k: earlier_score.snapshot(rows, historical[k], ships, area) for k in DIAGNOSTICS}
            _, hits = track_alerts(marked, scenes, point_value(known["cal_recall80"]))
            area_methods[arm] = dict(locked=known, retrospective=retrospect,
                                     conservative=working_points(early["conservative"], conservative=True),
                                     original_cut={k: earlier_score.snapshot(rows, cut, ships, area)
                                                   for k, cut in (("strict", STRICT), ("recall80", RAW))},
                                     changes=turnover(raw_hits, hits, scenes),
                                     adjustment_quantiles_by_day=size[arm],
                                     global_span=max(v[-1] for v in size[arm].values()) -
                                                 min(v[0] for v in size[arm].values()))
        archived = expected["scopes"][scope]["methods"]["original"]
        for mode in MODES:
            assert area_methods["original"]["locked"][mode] == archived["locked"][mode]
        assert area_methods["original"]["retrospective"] == archived["retrospective"]
        all_regions[scope] = dict(area_km2=area, ships=ships, area_budget=int(area // 1000),
                                  methods=area_methods)
    save(destination, dict(lock_sha256=sha256(freeze).hexdigest(), same_search_domain=True,
                           confirmation_scored=False, regions=all_regions))


def verify(data, project, destination, expand):
    assembled = fit(data, project, expand)
    hold = destination / "lock.json"
    result = destination / "results.json"
    with TemporaryDirectory(prefix="rd_tail_eval_") as td:
        lock2, res2 = Path(td) / "lock.json", Path(td) / "results.json"
        calibrate(data, project, lock2, expand, assembled)
        evaluate(data, project, lock2, res2, assembled)
        assert hold.read_bytes() == lock2.read_bytes()
        assert result.read_bytes() == res2.read_bytes()
    digest = sha256(result.read_bytes()).hexdigest()
    save(destination / "verification.json", dict(exact_retraining_and_replay=True,
                         results_sha256=digest, frozen_sha256=sha256(hold.read_bytes()).hexdigest(),
                         confirmation_scored=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("calibrate", "evaluate", "verify"))
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    p.add_argument("--july-only", action="store_true")
    p.add_argument("--destination", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    hold = args.destination / "lock.json"
    result = args.destination / "results.json"
    if args.stage == "calibrate":
        calibrate(args.data, args.project, hold, not args.july_only)
    elif args.stage == "evaluate":
        evaluate(args.data, args.project, hold, result)
    else:
        verify(args.data, args.project, args.destination, not args.july_only)
