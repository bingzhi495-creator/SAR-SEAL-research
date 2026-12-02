"""Check whether an earlier nonship history adds value to the fixed distance rule."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from model import EARLY, HERE, apply, audit, distance_weight, read_bank
from inputs import references, sphere
from study import EXPECTED_TRAIN_AND_LOCK, RAW, SCOPES, earlier_score, original, save, scene_for
from study import track_alerts, turnover
from history import two_dates

ARMS = ("original", "history", "distance", "history_and_distance")
MODES = ("cal_strict", "cal_recall80")


def candidate_sets(bank, historical, width):
    assert historical.shape == (len(bank.calls),)
    moved = apply(bank.calls, distance_weight(bank.distance), width)
    return dict(original=bank.calls, history=bank.calls[~historical],
                distance=moved, history_and_distance=moved[~historical])


def population(rows, n, area):
    cut = earlier_score.summarize(rows, n, area)
    return {m: earlier_score.snapshot(rows, cut[m], n, area) for m in MODES}


def calibrate(data, project):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    source = audit.ordinary(HERE / "lock.json")
    w = audit.read(source)["methods"]["distance"]["selected"]["cal_recall80"]["strength"]
    sets = {name: {} for name in ARMS}
    n, area = EXPECTED_TRAIN_AND_LOCK
    history_counts = {}
    for day in EARLY:
        bank = read_bank(data, day, "full")
        events, grid = references(project, data, day)
        ll = sphere(bank.calls, grid)
        historic = two_dates(project, ll)
        history_counts[day] = int(historic.sum())
        grid_loc = dict(zip(map(tuple, bank.calls[:, 1:]), ll, strict=True))
        for method, a in candidate_sets(bank, historic, w).items():
            rows, merge = mark_scene(events, [(float(v), grid_loc[r, c], 0) for v, r, c in a])
            assert not merge and len(rows) == len(a)
            sets[method][day] = rows
    locks = {name: population(rows, n, area) for name, rows in sets.items()}
    assert locks["original"]["cal_recall80"]["threshold"] == RAW
    assert locks["distance"]["cal_recall80"] == audit.read(source)["methods"]["distance"]["selected"]["cal_recall80"]["point"]
    return dict(locks=locks, width=w, history_flag_counts=history_counts,
                parent_lock_sha256=sha256(source.read_bytes()).hexdigest(),
                late_references_opened_before_freeze=False, formal_confirmation_scored=False)


def replay(data, project, lock_path):
    prior = audit.read(lock_path)
    assert not prior["late_references_opened_before_freeze"]
    w = prior["width"]
    assert sha256(audit.ordinary(HERE / "lock.json").read_bytes()).hexdigest() == prior["parent_lock_sha256"]
    outcome = {}
    for scope, (area, n) in SCOPES.items():
        day_reports, scenes, marked = {}, {}, {key: {} for key in ARMS}
        for day in audit.DAYS:
            o = audit.origin(data, day, original(data, day, "full"))
            ref = audit.references(project, data, day, o)[scope]
            bank = read_bank(data, day, scope)
            scene = scene_for(bank.calls, ref, o)
            history = two_dates(project, scene.positions)
            scenes[day] = scene
            close = bank.distance < 120.
            day_reports[day] = dict(history_flags=int(history.sum()), close_to_facility=int(close.sum()),
                                    both=int((history & close).sum()))
            for arm, values in candidate_sets(bank, history, w).items():
                marked[arm][day] = scene.mark(values)
        assert sum(len(sc.ship_ids) for sc in scenes.values()) == n
        _, baseline = track_alerts(marked["original"], scenes, RAW)
        methods = {}
        for arm, by_day in marked.items():
            rows = {k: [v[:2] for v in observations] for k, observations in by_day.items()}
            retrospective = earlier_score.summarize(rows, n, area)
            chosen = prior["locks"][arm]
            frozen = {m: earlier_score.snapshot(rows, None if v is None else v["threshold"], n, area)
                      for m, v in chosen.items()}
            eq = {m: earlier_score.snapshot(rows, retrospective[m], n, area)
                  for m in ("cal_recall80", "area", "area_precision90")}
            at_raw = earlier_score.snapshot(rows, RAW, n, area)
            high = frozen["cal_recall80"]
            _, new = track_alerts(by_day, scenes, None if high is None else high["threshold"])
            methods[arm] = dict(frozen=frozen, at_original_high_recall=at_raw,
                                retrospective=eq, changes=turnover(baseline, new, scenes))
        # Verify historical comparator matches its existing published high-recall operating points.
        h = methods["history"]["frozen"]["cal_recall80"]
        assert (h["tp"], h["fp"]) == {"full": (135, 479), "sub": (27, 59)}[scope]
        outcome[scope] = dict(area_km2=area, ships=n, overlap=day_reports, methods=methods)
    return dict(lock_sha256=sha256(lock_path.read_bytes()).hexdigest(),
                retrospective_auxiliary_catalogues=True, formal_confirmation_scored=False, scopes=outcome)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("calibrate", "replay", "check"))
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    a = p.parse_args()
    lock, output = HERE / "history_lock.json", HERE / "history_combo.json"
    if a.stage == "calibrate":
        save(lock, calibrate(a.data, a.project))
    elif a.stage == "replay":
        save(output, replay(a.data, a.project, lock))
    else:
        assert audit.read(lock) == calibrate(a.data, a.project)
        assert audit.read(output) == replay(a.data, a.project, lock)
