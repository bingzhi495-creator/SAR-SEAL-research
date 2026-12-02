"""Exploratory late-development combination motivated by two earlier replay outputs."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from study_change import (EARLY, EXPECTED_TRAIN_AND_LOCK, HERE, LATE, ORIGINAL_HIGH, RETRO, SCOPES,
                          adjusted, audit, earlier_score, original, points, rank_inputs, references,
                          reform, save, scene_for, sphere, track_alerts, turnover, two_dates)


def early_gate(data, project, width):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    n, area = EXPECTED_TRAIN_AND_LOCK
    bank = {}
    for day in EARLY:
        calls, _, _, ps, _ = reform(data, day, "full")
        truth, grid = references(project, data, day)
        xyz = sphere(calls, grid)
        hist = two_dates(project, xyz)
        fused = adjusted(calls, hist, ps["weak_current"], "catalogue_change", width)
        keep = ~hist
        np.testing.assert_array_equal(fused[:, 1:], calls[keep, 1:])
        marks, merged = mark_scene(truth, [(float(z), pt, 0) for z, pt in zip(fused[:, 0], xyz[keep], strict=True)])
        assert len(marks) == len(fused) and merged == 0
        bank[day] = marks
    return points(bank, n, area, ("cal_strict", "cal_recall80"))


def replay(data, project):
    lock_path = audit.ordinary(HERE / "lock.json")
    lock = audit.read(lock_path)
    selected = lock["selected"]["weak_current"]["cal_recall80"]
    width = selected["strength"]
    assert width == .5
    early = early_gate(data, project, width)
    result = {}
    for scope, (area, n) in SCOPES.items():
        rows = {}
        fixed = {}
        scenes = {}
        for day in LATE:
            calls, _, _, ps, _ = reform(data, day, scope)
            origin = audit.origin(data, day, original(data, day, "full"))
            truth = audit.references(project, data, day, origin)[scope]
            scene = scene_for(calls, truth, origin)
            hist = two_dates(project, scene.positions)
            scenes[day] = scene
            rows[day] = scene.mark(adjusted(calls, hist, ps["weak_current"], "catalogue_change", width))
            fixed[day] = scene.mark(calls[~hist])
        assert sum(len(s.ship_ids) for s in scenes.values()) == n
        view = rank_inputs(rows)
        cut = early["cal_recall80"]["threshold"]
        _, a = track_alerts(fixed, scenes, ORIGINAL_HIGH)
        _, b = track_alerts(rows, scenes, cut)
        result[scope] = dict(at_july_threshold=earlier_score.snapshot(view, cut, n, area),
                             at_original_threshold=earlier_score.snapshot(view, ORIGINAL_HIGH, n, area),
                             catalogue_at_original_threshold=earlier_score.snapshot(rank_inputs(fixed), ORIGINAL_HIGH, n, area),
                             turnover_vs_catalogue=turnover(a, b, scenes),
                             retrospective=points(view, n, area, RETRO))
    return dict(early_cut_selected_without_late_labels=True,
                hypothesis_suggested_after_component_late_replay=True,
                no_independent_confirmation=True,
                holdout_scored=False, old_lock_sha256=sha256(lock_path.read_bytes()).hexdigest(),
                adopted_width=width, newly_selected_july_points=early, scopes=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    out = replay(args.data, args.project)
    target = HERE / "combination_exploration.json"
    before = target.read_bytes() if target.is_file() else None
    save(target, out)
    if before is not None:
        assert target.read_bytes() == before

