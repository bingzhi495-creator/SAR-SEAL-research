"""Freeze July-only tails and thresholds and evaluate on the original proposal lists."""
import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np

from bank import HERE, MODELS, collect
from tail import SHAPES, TAIL_POINTS
from study_edge import (
    EARLY, EXPECTED_TRAIN_AND_LOCK, LATE, MODES, ORIGINAL_HIGH, RETRO, SCOPES,
    audit, changed, choose, earlier_score, original, points, rank_inputs, references,
    save, scene_for, sphere, two_dates,
)
from extract_edge import HERE as EDGE

WIDTHS = (0., .25, .5, 1., 2.)
BASELINES = ("original", "catalogue")
ARMS = (*BASELINES, *MODELS, *("catalogue_" + arm for arm in MODELS))


def widths(name):
    return (0.,) if name in BASELINES else WIDTHS


def adjust(bank, historical, name, width):
    proposal = bank.calls
    if width:
        column = MODELS.index(name.removeprefix("catalogue_"))
        proposal = changed(proposal, bank.penalty[:, column], width)
    return proposal[~historical] if name.startswith("catalogue") else proposal


def fit(data):
    reports = {d: collect(data, d, ("train",))[1] for d in EARLY}
    nll = np.mean([x["heldout_window_exceedance_nll"] for x in reports.values()], axis=0)
    choice = SHAPES[np.argmin(nll, axis=1)]
    return choice, dict(available_shapes=SHAPES.tolist(), selected=choice.tolist(),
                        average_validation_nll=nll.tolist(), train=reports)


def calibrate(data, project, dest):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    shape, trained = fit(data)
    n, area = EXPECTED_TRAIN_AND_LOCK
    ranks = {arm: {w: {} for w in widths(arm)} for arm in ARMS}
    detail = {}
    for d in EARLY:
        banks, diagnostics = collect(data, d, ("full",), shape)
        bank = banks["full"]
        np.testing.assert_array_equal(bank.calls, original(data, d, "full"))
        truth, grid = references(project, data, d)
        xyz = sphere(bank.calls, grid)
        labels = dict(Counter(k for k, _ in truth))
        hist = two_dates(project, xyz)
        lookup = dict(zip(map(tuple, bank.calls[:, 1:]), xyz, strict=True))
        detail[d] = dict(roles=labels, forecast=diagnostics)
        for name in ARMS:
            for width in widths(name):
                calls = adjust(bank, hist, name, width)
                tuples = [(float(z), lookup[r, c], 0) for z, r, c in calls]
                marks, merged = mark_scene(truth, tuples)
                assert len(marks) == len(calls) and not merged
                ranks[name][width][d] = marks
    assert sum(x["roles"]["ship"] for x in detail.values()) == n
    trials = {arm: [dict(strength=w, **points(by_day, n, area, MODES)) for w, by_day in grid.items()]
              for arm, grid in ranks.items()}
    selection = {arm: {mode: choose(trials[arm], mode) for mode in MODES} for arm in ARMS}
    older = audit.read(EDGE / "lock.json")["locked"]
    for a in BASELINES:
        assert selection[a] == older[a]
    save(dest, dict(calibration_references=n, area_km2=area, pooled_gpd=trained, forecast_early=detail,
                    locked=selection, trials=trials, forecast_ratios=TAIL_POINTS.tolist(),
                    feature_order=list(MODELS), polar_order=["VV", "VH"],
                    late_labels_before_lock=False, formal_confirmation_scored=False))


def evaluation(inputs, options, n, area, name):
    def rank(width):
        return rank_inputs({d: scene.mark(adjust(bank, hist, name, width))
                            for d, (scene, bank, hist) in inputs.items()})
    locked, diagnostic = {}, {}
    for mode, item in options.items():
        marks = rank(item["strength"])
        threshold = None if item["point"] is None else item["point"]["threshold"]
        locked[mode] = earlier_score.snapshot(marks, threshold, n, area)
        if mode == "cal_recall80":
            diagnostic = points(marks, n, area, RETRO)
    fixed = rank(0. if name in BASELINES else 1.)
    return dict(locked=locked, retrospective=diagnostic,
                width1_at_original_cutoff=earlier_score.snapshot(fixed, ORIGINAL_HIGH, n, area),
                width1_retrospective=points(fixed, n, area, RETRO))


def replay(data, project, source, dest):
    early = audit.read(source)
    assert not early["late_labels_before_lock"] and not early["formal_confirmation_scored"]
    inputs = {scope: {} for scope in SCOPES}
    by_day = {}
    for d in LATE:
        banks, receipt = collect(data, d, tuple(SCOPES), early["pooled_gpd"]["selected"])
        origin = audit.origin(data, d, original(data, d, "full"))
        truth = audit.references(project, data, d, origin)
        coverage = {}
        for scope, bank in banks.items():
            np.testing.assert_array_equal(bank.calls, original(data, d, scope))
            scene = scene_for(bank.calls, truth[scope], origin)
            high = bank.calls[:, 0] >= ORIGINAL_HIGH
            coverage[scope] = dict(whole=len(bank.calls), supported=int(bank.valid.sum()),
                                   high=int(high.sum()), high_supported=int(np.sum(high & bank.valid)),
                                   high_changed=np.sum((high & bank.valid)[:, None] & (bank.penalty > 0),
                                                       axis=0).tolist())
            inputs[scope][d] = (scene, bank, two_dates(project, scene.positions))
        by_day[d] = dict(coverage=coverage, forecast=receipt)
    out, before = {}, audit.read(EDGE / "results.json")["scopes"]
    for scope, (area, n) in SCOPES.items():
        assert sum(len(x[0].ship_ids) for x in inputs[scope].values()) == n
        models = {a: evaluation(inputs[scope], early["locked"][a], n, area, a) for a in ARMS}
        for base in BASELINES:
            for k in ("locked", "retrospective"):
                assert models[base][k] == before[scope]["methods"][base][k]
        out[scope] = dict(ship_references=n, area_km2=area, extra_budget=int(area//1000), methods=models)
    import hashlib
    save(dest, dict(early_lock_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), days=by_day,
                    scopes=out, formal_confirmation_scored=False, no_radar_payload_created=True))


def verify(data, project):
    with TemporaryDirectory(prefix="rd_pareto_replay_") as tmp:
        import hashlib
        lock, result = (Path(tmp) / x for x in ("lock.json", "results.json"))
        calibrate(data, project, lock)
        replay(data, project, lock, result)
        for p in (lock, result):
            assert p.read_bytes() == (HERE / p.name).read_bytes(), p.name
        save(HERE / "verification.json", dict(exact_replay=True, baseline_geometry_and_scores_exact=True,
                    hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (lock, result)},
                    formal_confirmation_scored=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("calibrate", "replay", "verify"))
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    a = p.parse_args()
    if a.phase == "calibrate":
        calibrate(a.data, a.project, HERE / "lock.json")
    elif a.phase == "replay":
        replay(a.data, a.project, HERE / "lock.json", HERE / "results.json")
    else:
        verify(a.data, a.project)