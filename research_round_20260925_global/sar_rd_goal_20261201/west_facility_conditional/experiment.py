"""Register July-only correction widths and thresholds, then score historical West scenes."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from model import EARLY, HARD, HERE, NEAR, PUBLIC, WIDTHS, audit, estimates, fit, penalties, read_bank
from inputs import references, sphere
from study import EXPECTED_TRAIN_AND_LOCK, RAW, SCOPES, STRICT, earlier_score, original, save
from study import scene_for, track_alerts, turnover

MODES = ("cal_strict", "cal_recall80")
RETRO = ("cal_recall80", "area", "area_precision90")


def specs(penal):
    return {"original": (0.,), "hard_50m": (0.,), **{arm: WIDTHS for arm in penal}}


def choose(options, use):
    available = [x for x in options if x[use] is not None]
    if not available:
        return {"strength": 0., "point": None}

    def preference(x):
        tp, fp = x[use]["tp"], x[use]["fp"]
        return (-tp, fp, x["strength"]) if use == "cal_strict" else (fp, -tp, x["strength"])

    selected = min(available, key=preference)
    return dict(strength=selected["strength"], point=selected[use])


def coverage(bank, sites):
    defined = np.isfinite(bank.distance)
    return dict(candidates=len(defined), within_50m=int((bank.distance <= HARD).sum()),
                within_120m=int((bank.distance < NEAR).sum()), finite_catalogue=int(defined.sum()),
                direction_available_within_120m=int((bank.direction["supported"] & (bank.distance < NEAR)).sum()),
                matched_shift_comparator=int(bank.comparable.any(axis=1).sum()),
                matched_shift_comparator_within_120m=int((bank.comparable.any(axis=1) & (bank.distance < NEAR)).sum()),
                from_training_site_within_120m=int((np.isin(bank.group, list(sites)) & (bank.distance < NEAR)).sum()))


def calibrate(data, project, output, built=None):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    models, sites, population = fit(data, project) if built is None else built
    n, area = EXPECTED_TRAIN_AND_LOCK
    early, keys = {}, {}
    for day in EARLY:
        bank = read_bank(data, day, "full")
        np.testing.assert_array_equal(original(data, day, "full"), bank.calls)
        events, grid = references(project, data, day)
        keys[day] = dict(search=coverage(bank, sites), roles=dict(Counter(k for k, _ in events)))
        values = penalties(bank, models)
        position = dict(zip(map(tuple, bank.calls[:, 1:]), sphere(bank.calls, grid), strict=True))
        for arm, widths in specs(values).items():
            for w in widths:
                after = estimates(bank.calls, values, arm, w, bank.distance)
                marks, merged = mark_scene(events, [(float(num), position[row, col], 0)
                                                   for num, row, col in after])
                assert not merged and len(marks) == len(after)
                early.setdefault(arm, {}).setdefault(w, {})[day] = marks
    assert sum(col["roles"]["ship"] for col in keys.values()) == n
    items = {}
    for arm, by_width in early.items():
        a = []
        b = []
        for strength, rows in by_width.items():
            found = earlier_score.summarize(rows, n, area)
            strict_roles = earlier_score.summarize(rows, n, area, conservative=True)
            a.append(dict(strength=strength, **{m: earlier_score.snapshot(rows, found[m], n, area) for m in MODES}))
            b.append(dict(strength=strength, **{m: earlier_score.snapshot(rows, strict_roles[m], n, area, conservative=True)
                                               for m in MODES}))
        items[arm] = dict(selected={m: choose(a, m) for m in MODES},
                          conservative={m: choose(b, m) for m in MODES}, trials=a, conservative_trials=b)
    historic = audit.read(PUBLIC / "dense_polar_channels/calibration.json")["aligned"]["locked"]
    for m in MODES:
        for field in ("threshold", "breakdown"):
            assert items["original"]["selected"][m]["point"][field] == historic[m][field]
    save(output, dict(early_area_km2=area, early_ships=n, fit=population, source_coverage=keys,
                      methods=items, early_reproduces_original_thresholds=True,
                      no_late_labels_before_lock=True, confirmation_scored=False))


def observed_at(rows, threshold, bank, prior_sites):
    if threshold is None:
        return {}
    bins = {"within_50": bank.distance <= HARD, "within_120": bank.distance < NEAR,
            "within_120_previously_seen_training_site": (bank.distance < NEAR) & np.isin(bank.group, list(prior_sites))}
    return {k: dict(Counter(role for score, role, _, row in rows if score >= threshold and mask[row]))
            for k, mask in bins.items()}


def retrieval(calls, penalty, arm, width, bank, scene):
    after = estimates(calls, penalty, arm, width, bank.distance)
    return scene.mark(after)


def replay(data, project, lock_path, output, built=None):
    frozen_bytes = audit.ordinary(lock_path).read_bytes()
    frozen = json.loads(frozen_bytes)
    models, sites, details = fit(data, project) if built is None else built
    assert details == frozen["fit"] and frozen["no_late_labels_before_lock"]
    result = {}
    for scope, (area, n) in SCOPES.items():
        scenes, features, support = {}, {}, {}
        for day in audit.DAYS:
            origin = audit.origin(data, day, original(data, day, "full"))
            truth = audit.references(project, data, day, origin)[scope]
            bank = read_bank(data, day, scope)
            np.testing.assert_array_equal(bank.calls, original(data, day, scope))
            scenes[day] = scene_for(bank.calls, truth, origin)
            features[day] = bank, penalties(bank, models)
            support[day] = coverage(bank, sites)
        assert sum(len(s.ship_ids) for s in scenes.values()) == n
        output_methods = {}
        prior_rows = {d: s.mark(features[d][0].calls) for d, s in scenes.items()}
        _, initial = track_alerts(prior_rows, scenes, RAW)
        for arm, line in frozen["methods"].items():
            fitted, extra, common, rows_by_radius = {}, {}, {}, {}
            variants = {}

            def marks(strength):
                if strength not in variants:
                    variants[strength] = {
                        day: retrieval(bank.calls, penalty, arm, strength, bank, scenes[day])
                        for day, (bank, penalty) in features.items()
                    }
                return variants[strength]

            def strips(table):
                return {d: [r[:2] for r in entry] for d, entry in table.items()}

            def at(table, cutoff, conservative=False):
                return earlier_score.snapshot(strips(table), cutoff, n, area, conservative=conservative)

            for mode in MODES:
                locked = line["selected"][mode]
                point = locked["point"]
                cutoff = None if point is None else point["threshold"]
                table = marks(locked["strength"])
                fitted[mode] = at(table, cutoff)
                rows_by_radius[mode] = {d: observed_at(t, cutoff, features[d][0], sites) for d, t in table.items()}
                vanilla = STRICT if mode == MODES[0] else RAW
                common[mode] = at(table, vanilla)
                locked_c = line["conservative"][mode]
                c = locked_c["point"]
                extra[mode] = at(marks(locked_c["strength"]), None if c is None else c["threshold"], True)
            active = marks(line["selected"]["cal_recall80"]["strength"])
            s = strips(active)
            retro = earlier_score.summarize(s, n, area)
            v = fitted["cal_recall80"]
            _, new = track_alerts(active, scenes, None if v is None else v["threshold"])
            output_methods[arm] = dict(frozen=fitted, original_cut=common, conservative=extra,
                                       retrospect={m: at(active, retro[m]) for m in RETRO},
                                       catalogue_strata_at_lock=rows_by_radius,
                                       changes=turnover(initial, new, scenes))
        older = audit.read(PUBLIC / "west_native_window_transfer/results.json")["scopes"][scope]["methods"]["original"]
        for m in MODES:
            assert output_methods["original"]["frozen"][m] == older["locked"][m]
        result[scope] = dict(area_km2=area, ships=n, budget=int(area // 1000),
                             catalogue_support=support, methods=output_methods)
    save(output, dict(lock_sha256=sha256(frozen_bytes).hexdigest(), retrospective_catalogue=True,
                      confirmation_scored=False, scopes=result))


def verify(data, project):
    training = fit(data, project)
    with TemporaryDirectory(prefix="rd_facility_replay_") as temporary:
        p = Path(temporary)
        lock, results = p / "lock.json", p / "results.json"
        calibrate(data, project, lock, training)
        replay(data, project, lock, results, training)
        digests = {}
        for f in (lock, results):
            assert f.read_bytes() == (HERE / f.name).read_bytes()
            digests[f.name] = sha256(f.read_bytes()).hexdigest()
    save(HERE / "verification.json", dict(replay_exact=True, digests=digests,
                                          confirmation_scored=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("calibrate", "replay", "verify"))
    cli.add_argument("data", type=Path)
    cli.add_argument("project", type=Path)
    a = cli.parse_args()
    if a.phase == "calibrate":
        calibrate(a.data, a.project, HERE / "lock.json")
    elif a.phase == "replay":
        replay(a.data, a.project, HERE / "lock.json", HERE / "results.json")
    else:
        verify(a.data, a.project)
