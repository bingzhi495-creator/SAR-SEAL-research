"""Lock equal-support ambiguity models early, then replay the unchanged search."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_paired_identity_distill"))
from student import EARLY, audit, labelled, read_rd, sphere
from inputs import references
from study import EXPECTED_TRAIN_AND_LOCK, RAW, SCOPES, STRICT, earlier_score, original
from study import save, scene_for, track_alerts, turnover
sys.path.insert(0, str(PUBLIC))
from focused_teacher_hard_pairs.study import exclusive, group_pairs, ranking
from west_native_window_transfer.bounds import CandidateBank, optimistic_bounds

MODEL_ARMS = {"score_and_support": None, "azimuth_parent": 0, "rotated_parent": 1}
ARMS = ("original", *MODEL_ARMS, "physical_rule", "rotated_rule")
MODES = ("cal_strict", "cal_recall80")
TRAIN = EARLY[1]


def inputs(data, day, scope):
    calls, _ = read_rd(data, day, scope)
    path = data / HERE.name / f"{day}_measurements.npz"
    if day == EARLY[0] and not path.exists():
        n = len(calls)
        return calls, np.zeros((n, 2, 2), "f4"), np.zeros((n, 2), int), np.zeros((n, 4), bool)
    with np.load(audit.ordinary(path), allow_pickle=False) as a:
        np.testing.assert_array_equal(calls, a[f"{scope}_calls"])
        both, support = (a[f"{scope}_{key}"] for key in ("features", "support"))
        flags = np.column_stack([a[f"{scope}_{k}"] for k in ("geom", "along", "rotated", "common")])
    assert both.shape == (len(calls), 2, 2) and np.isfinite(both).all()
    assert flags.shape == (len(calls), 4) and flags.dtype == bool
    assert np.all(~flags[:, 3, None] | flags[:, :3])
    return calls, both, support, flags


def vector(calls, both, support, arm):
    choice = MODEL_ARMS[arm]
    directions = (support >= 16).sum(axis=1)
    density = np.where(support >= 16, support, 0).sum(axis=1)
    physical = both[:, choice] if choice is not None else np.zeros((len(calls), 2))
    return np.column_stack((calls[:, 0], directions, density, physical))


def fit(data, project):
    calls, both, support, flags = inputs(data, TRAIN, "train")
    ids, role, _ = labelled(data, project, TRAIN, calls)
    common = (role > 0) & flags[ids, 3]
    rows = ids[common]
    y = role[common] == 2
    models, methods = {}, {}
    if len(np.unique(y)) == 2:
        for arm in MODEL_ARMS:
            x = vector(calls[rows], both[rows], support[rows], arm)
            center, scale = x.mean(0), x.std(0)
            scale[scale <= 1e-8] = 1.
            x = (x - center) / scale
            classifier = LogisticRegression(C=1., solver="lbfgs", class_weight="balanced",
                                            tol=1e-9, max_iter=200).fit(x, y)
            assert classifier.n_iter_[0] < 200
            models[arm] = (center, scale, classifier)
            methods[arm] = dict(parameter_slots=x.shape[1] + 1, iterations=int(classifier.n_iter_[0]),
                                training_accuracy=float(classifier.score(x, y)))
    receipt = dict(day=TRAIN, candidates=len(calls), coverage=flags.sum(0).tolist(),
                   matched_by_role={"ship": int((role == 2).sum()), "explicit_nonship": int((role == 1).sum())},
                   used_by_role={"ship": int(y.sum()), "explicit_nonship": int((~y).sum())},
                   parameter_count_includes_intercept=True, methods_fitted=methods)
    return models, receipt


def predict(data, day, scope, models):
    calls, both, support, flags = inputs(data, day, scope)
    ready = flags[:, 3]
    report = {"original": calls}

    def change(addition):
        out = calls.copy()
        out[ready, 0] += addition
        assert np.array_equal(out[~ready], calls[~ready]) and np.isfinite(out).all()
        return out

    for name, (center, scale, model) in models.items():
        x = vector(calls[ready], both[ready], support[ready], name)
        additional = model.decision_function((x - center) / scale) if len(x) else np.empty(0)
        report[name] = change(additional)
    report["physical_rule"] = change(-np.maximum(0., both[ready, 0, 0]))
    report["rotated_rule"] = change(-np.maximum(0., both[ready, 1, 0]))
    return report, both, flags


def calibration(data, project, output, trained=None):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    models, fit_report = fit(data, project) if trained is None else trained
    n, area = EXPECTED_TRAIN_AND_LOCK
    outcomes, meta = {}, {}
    for day in EARLY:
        banks, _, flags = predict(data, day, "full", models)
        events, grid = references(project, data, day)
        loc = sphere(banks["original"], grid)
        meta[day] = dict(candidates=len(flags), coverage=flags.sum(0).tolist(), ships=sum(k == "ship" for k, _ in events))
        for arm, a in banks.items():
            mark, merged = mark_scene(events, [(float(s), location, 0)
                                               for s, location in zip(a[:, 0], loc, strict=True)])
            assert len(mark) == len(flags) and not merged
            outcomes.setdefault(arm, {})[day] = mark
    assert sum(row["ships"] for row in meta.values()) == n

    def setup(conservative=False):
        locked = {}
        for arm, rows in outcomes.items():
            summaries = earlier_score.summarize(rows, n, area, conservative=conservative)
            locked[arm] = {mode: earlier_score.snapshot(rows, summaries[mode], n, area, conservative=conservative)
                           for mode in MODES}
        return locked

    main = setup()
    historical = audit.read(PUBLIC / "dense_polar_channels/calibration.json")["aligned"]["locked"]
    for m in MODES:
        for field in ("threshold", "breakdown"):
            assert main["original"][m][field] == historical[m][field]
    save(output, dict(record=fit_report, support=meta, locked=main, conservative=setup(True),
                      early_ships=n, early_area_km2=area,
                      scored_formal_confirmation=False, opened_late_references_before_lock=False))


def diagnostic(scene, calls, events, origin, values, flags):
    rows, ship = exclusive(calls, events, origin)
    common = flags[rows, 3]
    p, n = group_pairs(calls[rows, 0], ship, common, .15)
    p, n = rows[p], rows[n]
    d = {name: ranking(v, p, n) for name, v in
         (("original", calls[:, 0]), ("smaller_parent_azimuth", -values[:, 0, 0]),
          ("smaller_parent_rotated", -values[:, 1, 0]))}
    ready = flags[:, 3]
    at = [v for v in scene.mark(calls) if v[0] >= RAW]
    truth_bins = {}
    for _, kind, _, row in at:
        outcome = truth_bins.setdefault(kind, Counter())
        outcome["all"] += 1
        if ready[row]:
            outcome["common"] += 1
            outcome["azimuth_brighter"] += int(values[row, 0, 0] > 0.)
            outcome["rotated_brighter"] += int(values[row, 1, 0] > 0.)
    return dict(pairs=len(p), near_score_order=d, original_high_cut_by_role=truth_bins,
                measured_known_ship=int((ship & common).sum()),
                measured_known_nonship=int((~ship & common).sum()))


def evaluate(data, project, fixed, output, trained=None):
    locked = audit.ordinary(fixed).read_bytes()
    cfg = json.loads(locked)
    assert cfg["opened_late_references_before_lock"] is False
    models, record = fit(data, project) if trained is None else trained
    assert record == cfg["record"]
    results = {}
    for scope, (area, n) in SCOPES.items():
        model_days, scenes, checks, upper = {}, {}, {}, {}
        ranges = {}
        for day in audit.DAYS:
            origin = audit.origin(data, day, original(data, day, "full"))
            ref = audit.references(project, data, day, origin)[scope]
            banks, values, flags = predict(data, day, scope, models)
            calls = banks["original"]
            scene = scene_for(calls, ref, origin)
            scenes[day] = scene
            ready = flags[:, 3]
            upper[day] = CandidateBank(calls[:, 0], ready, scene.neighbors, len(ref))
            checks[day] = diagnostic(scene, calls, ref, origin, values, flags)
            ranges[day] = dict(candidates=len(calls), coverage=flags.sum(0).tolist())
            for arm, a in banks.items():
                model_days.setdefault(arm, {})[day] = scene.mark(a)
        assert sum(len(s.ship_ids) for s in scenes.values()) == n
        methods = {}
        _, raw = track_alerts(model_days["original"], scenes, RAW)
        for arm, marks in model_days.items():
            rows = {d: [row[:2] for row in values] for d, values in marks.items()}
            indicators = earlier_score.summarize(rows, n, area)

            def at(point, conservative=False):
                cut = None if point is None else point["threshold"]
                return earlier_score.snapshot(rows, cut, n, area, conservative=conservative)

            own = {k: at(v) for k, v in cfg["locked"][arm].items()}
            _, current = track_alerts(marks, scenes, None if own["cal_recall80"] is None else own["cal_recall80"]["threshold"])
            methods[arm] = dict(locked=own, turnover=turnover(raw, current, scenes),
                                conservative={k: at(v, True) for k, v in cfg["conservative"][arm].items()},
                                original_threshold={k: earlier_score.snapshot(rows, x, n, area)
                                                    for k, x in (("high_recall", RAW), ("strict", STRICT))},
                                historical={k: earlier_score.snapshot(rows, indicators[k], n, area)
                                            for k in ("cal_recall80", "area", "area_precision90")})
        source = audit.read(PUBLIC / "west_native_window_transfer/results.json")["scopes"][scope]["methods"]["original"]
        assert all(methods["original"]["locked"][m] == source["locked"][m] for m in MODES)
        results[scope] = dict(area_km2=area, known_ships=n, budget=int(area // 1000),
                              observed=ranges, diagnostic=checks, methods=methods,
                              only_shared_parent_support_rows_change_bound=optimistic_bounds(
                                  upper, int(area // 1000), {"original_high_recall": RAW, "original_strict": STRICT}))
    save(output, dict(lock_sha256=sha256(locked).hexdigest(), original_candidate_centers_unchanged=True,
                      scored_formal_confirmation=False, regions=results))


def verify(data, project):
    trained = fit(data, project)
    with TemporaryDirectory(prefix="rd_ambiguity_audit_") as temporary:
        location = Path(temporary)
        lock, result = location / "lock.json", location / "results.json"
        calibration(data, project, lock, trained)
        evaluate(data, project, lock, result, trained)
        assert lock.read_bytes() == (HERE / lock.name).read_bytes()
        assert result.read_bytes() == (HERE / result.name).read_bytes()
        save(HERE / "verification.json", dict(calibration_and_replay_exact=True,
                         lock_sha256=sha256(lock.read_bytes()).hexdigest(),
                         results_sha256=sha256(result.read_bytes()).hexdigest(), formal_confirmation_scored=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("calibrate", "evaluate", "verify"))
    cli.add_argument("data", type=Path)
    cli.add_argument("project", type=Path)
    args = cli.parse_args()
    if args.phase == "calibrate":
        calibration(args.data, args.project, HERE / "lock.json")
    elif args.phase == "evaluate":
        evaluate(args.data, args.project, HERE / "lock.json", HERE / "results.json")
    else:
        verify(args.data, args.project)
