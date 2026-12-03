"""Train equal-capacity cross-polarization texture scorers and lock the early replay."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from phase_features import assemble

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / name) for name in ("west_rd_budget_integer",)]
from fit_budget import labelled
from study_budget import (
    BASELINES, EARLY, EXPECTED_TRAIN_AND_LOCK, LATE, MODES, ORIGINAL_HIGH, SCOPES,
    audit, choose, earlier_score, evaluate_one, move, original, points, references,
    rank_inputs, scene_for, sphere, track_alerts, two_dates,
)

FEATURES = ("marginal", "registered", "shuffled")
ARMS = (*BASELINES, *FEATURES, *("catalogue_" + name for name in FEATURES))
WIDTHS = (0., .25, .5, .75, 1.)
RECALL = "cal_recall80"
PROTOCOL = HERE / "PROTOCOL_ZH.md"


def pretty(path, item):
    with path.open("x", encoding="utf8") as stream:
        json.dump(item, stream, indent=2, allow_nan=False)
        stream.write("\n")


def load(data, day, scope):
    if day not in (*EARLY, *LATE) or scope not in ("full", "sub", "train"):
        raise ValueError("Ordinary development dates and scopes only")
    file = audit.ordinary(data / "rd_masked_patch_rank" / f"{day}_patches.npz")
    with np.load(file, allow_pickle=False) as bank:
        calls, patch, mask = (bank[f"{scope}_{field}"] for field in ("calls", "patches", "mask"))
    if scope != "train":
        np.testing.assert_array_equal(calls, original(data, day, scope))
    assert np.isfinite(patch).all() and np.all(mask[:, 2, 2])
    return calls, assemble(calls[:, 0], patch.astype(float), mask)


def normalized(x, center, spread):
    return np.column_stack((np.ones(len(x)), np.clip((x - center) / spread, -5., 5.)))


def fit(data, project):
    fids = {name: [] for name in FEATURES}
    labels, counts = [], {}
    for day in EARLY:
        calls, slots = load(data, day, "train")
        ix, role, _ = labelled(data, project, day, calls)
        good = slots["registered"][0][ix] & (role > 0)
        for name in FEATURES:
            fids[name].append(slots[name][1][ix[good]])
        labels.append(role[good] == 2)
        counts[day] = dict(ships=int((role[good] == 2).sum()), nonships=int((role[good] == 1).sum()),
                           known_labels=int((role > 0).sum()), measured=int(good.sum()))
    y = np.concatenate(labels).astype(float) * 2 - 1
    weight = np.where(y > 0, .5 / (y > 0).sum(), .5 / (y < 0).sum())
    models, stats = {}, {}
    for name, portions in fids.items():
        x = np.concatenate(portions)
        center = np.median(x, axis=0)
        spread = np.maximum(np.quantile(x, .75, axis=0) - np.quantile(x, .25, axis=0), .05)
        x = normalized(x, center, spread)

        def loss(w):
            yz = y * (x @ w)
            ridge = np.r_[0., w[1:]]
            value = weight @ np.logaddexp(0., -yz) + .025 * (ridge @ ridge)
            jac = -(weight * y * expit(-yz)) @ x + .05 * ridge
            return value, jac

        w0 = np.zeros(x.shape[1])
        result = minimize(loss, w0, jac=True, method="L-BFGS-B", options={"maxiter": 160})
        if not result.success:
            raise RuntimeError(result.message)
        models[name] = (center, spread, result.x)
        stats[name] = dict(parameters=len(w0), iterations=int(result.nit), initial=float(loss(w0)[0]),
                           final=float(result.fun))
    return models, dict(per_day=counts, alphas=stats, negative_class="explicit_nonship")


def correction(slots, models):
    values = {"original": np.zeros(len(slots["registered"][0]))}
    for name, (good, x) in slots.items():
        center, spread, w = models[name]
        z = expit(-normalized(x, center, spread) @ w)
        values[name] = np.where(good, -z, 0.)
    return values


def coverage(calls, slots):
    good = slots["registered"][0]
    return dict(candidates=len(good), measured=int(good.sum()), original_high=int((calls[:, 0] >= ORIGINAL_HIGH).sum()),
                measured_at_original_high=int((good & (calls[:, 0] >= ORIGINAL_HIGH)).sum()))


def early_workpoints(data, project, models, receipt, destination):
    from score_ground import mark_scene

    n, area = EXPECTED_TRAIN_AND_LOCK
    early = {}
    stages = {key: {w: {} for w in ((0.,) if key in BASELINES else WIDTHS)} for key in ARMS}
    for day in EARLY:
        calls, slots = load(data, day, "full")
        truth, grid = references(project, data, day)
        xyz = sphere(calls, grid)
        history = two_dates(project, xyz)
        by_position = dict(zip(map(tuple, calls[:, 1:]), xyz, strict=True))
        shifts = correction(slots, models)
        early[day] = dict(**coverage(calls, slots), references=dict(Counter(role for role, _ in truth)))
        for arm, series in stages.items():
            for w in series:
                scores = move(calls, shifts, history, arm, w)
                tags, merged = mark_scene(truth, [(float(z), by_position[r, c], 0) for z, r, c in scores])
                assert not merged
                series[w][day] = tags

    all_points, locked, protected = {}, {}, {}
    for arm, settings in stages.items():
        all_points[arm] = [dict(strength=w, **points(by_day, n, area, MODES)) for w, by_day in settings.items()]
        locked[arm] = {mode: choose(all_points[arm], mode) for mode in MODES}
        if arm not in BASELINES:
            base = "catalogue" if arm.startswith("catalogue") else "original"
            counts = earlier_score.snapshot(rank_inputs(stages[base][0.]), ORIGINAL_HIGH, n, area)
            scores = [dict(strength=w, point=earlier_score.snapshot(rank_inputs(by_day), ORIGINAL_HIGH, n, area))
                      for w, by_day in settings.items()]
            floors = {d: counts["days"][d]["tp"] for d in EARLY}
            eligible = [item for item in scores if all(item["point"]["days"][d]["tp"] >= needed
                                                       for d, needed in floors.items())]
            best = min(eligible, key=lambda item: (item["point"]["fp"], -item["point"]["tp"], item["strength"]))
            protected[arm] = dict(floors=floors, chosen=best, trials=scores)
            locked[arm]["protected_original_high"] = best

    old = audit.read(PUBLIC / "west_grd_tile_recovery/lock.json")["locked"]
    for base in BASELINES:
        assert locked[base] == old[base]
    pretty(destination, dict(protocol_sha256=sha256(PROTOCOL.read_bytes()).hexdigest(),
                              source_sha256=sha256((HERE / "phase_features.py").read_bytes()).hexdigest(),
                              training=receipt, early=early, protected_original_high=protected,
                              locked=locked, late_labels_before_lock=False, formal_confirmation_scored=False))


def late_replay(data, project, models, receipt, locked_path, destination):
    lock = audit.read(locked_path)
    assert lock["training"] == receipt and not lock["late_labels_before_lock"]
    assert lock["protocol_sha256"] == sha256(PROTOCOL.read_bytes()).hexdigest()
    assert lock["source_sha256"] == sha256((HERE / "phase_features.py").read_bytes()).hexdigest()
    known = audit.read(PUBLIC / "west_grd_tile_recovery/results.json")["scopes"]
    out = {}
    for scope, (area, n) in SCOPES.items():
        day_rows, scenes, before, info = {}, {}, {}, {}
        for day in LATE:
            calls, x = load(data, day, scope)
            origin = audit.origin(data, day, original(data, day, "full"))
            events = audit.references(project, data, day, origin)[scope]
            scene = scene_for(calls, events, origin)
            day_rows[day] = calls, correction(x, models), two_dates(project, scene.positions)
            scenes[day], before[day] = scene, scene.mark(calls)
            info[day] = coverage(calls, x)
        assert sum(len(s.ship_ids) for s in scenes.values()) == n
        _, baseline_hits = track_alerts(before, scenes, ORIGINAL_HIGH)
        methods = {arm: evaluate_one(arm, lock["locked"][arm], day_rows, scenes, n, area, baseline_hits)
                   for arm in ARMS}
        for arm in BASELINES:
            for key in ("locked", "retrospective"):
                assert methods[arm][key] == known[scope]["methods"][arm][key]
        out[scope] = dict(references=n, area_km2=area, budget=int(area//1000), coverage=info, methods=methods)
    pretty(destination, dict(lock_sha256=sha256(locked_path.read_bytes()).hexdigest(), scopes=out,
                             no_new_candidate_or_weight_saved=True, formal_confirmation_scored=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("calibrate", "evaluate", "verify"))
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    a = p.parse_args()
    sys.path[:0] = list(map(str, (a.project / "tools_local", a.project / "power_rd_projection", a.project)))
    model, trained = fit(a.data, a.project)
    lock, result = HERE / "lock.json", HERE / "results.json"
    if a.phase == "calibrate":
        early_workpoints(a.data, a.project, model, trained, lock)
    elif a.phase == "evaluate":
        late_replay(a.data, a.project, model, trained, lock, result)
    else:
        with TemporaryDirectory(prefix="ordinary_crosspol_verify_") as temp:
            c, d = (Path(temp) / x for x in ("lock.json", "results.json"))
            early_workpoints(a.data, a.project, model, trained, c)
            late_replay(a.data, a.project, model, trained, c, d)
            assert c.read_bytes() == lock.read_bytes() and d.read_bytes() == result.read_bytes()
            pretty(HERE / "verification.json", dict(reproduced=["lock.json", "results.json"],
                   files={x.name: sha256(x.read_bytes()).hexdigest() for x in (c, d)},
                   original_and_catalogue_reproduced=True, formal_confirmation_scored=False))


if __name__ == "__main__":
    main()

