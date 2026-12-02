"""Select July-only thresholds, then replay historical West Africa observations."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_budget_recovery"))
from replay import audit, SCOPES, scene_for, union_capacity, turnover
from replay import snapshot as snapshot_with_ids

EARLY = ("20200719", "20200724")
EARLY_ROLES = {"20200719": dict(ship=36, nonship=24, uncertain=5),
               "20200724": dict(ship=52, nonship=18, uncertain=9)}
EARLY_AREA = (833033 + 2243659) * .0004
METHODS = ("mean", "seed_271", "seed_619", "dense_min", "dense_near",
           "fixed_min", "fixed_common", "fixed_shift", "normalized_mean", "normalized_min")
INFERRED_METHODS = METHODS[:-2]
EXTRA = ("explicit_nonship", "unmatched", "duplicate")


def save(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")


def original_seed_readout(data, day, scope):
    path = audit.ordinary(data / "polar_envelope_gate" / f"features_{day}.npz")
    with np.load(path, allow_pickle=False) as z:
        calls, seed = z[scope + "_calls"], z[scope + "_seed_logits"]
    np.testing.assert_array_equal(seed.astype("f4").mean(axis=1), calls[:, 0])
    return calls, seed


def early_scales(data):
    early = np.concatenate([original_seed_readout(data, day, "full")[1] for day in EARLY])
    assert early.shape == (11012, 2)
    q1, q3 = np.quantile(early, [.25, .75], axis=0)
    return dict(median=np.median(early, axis=0).tolist(), iqr=(q3 - q1).tolist())


def read_scores(data, scratch, day, scope, scales):
    with np.load(audit.ordinary(scratch / f"{day}_scores.npz"), allow_pickle=False) as z:
        scores = {method: z[scope + "_" + method] for method in INFERRED_METHODS}
    calls, seed = original_seed_readout(data, day, scope)
    np.testing.assert_array_equal(calls, scores["mean"])
    np.testing.assert_allclose(seed.min(axis=1), scores["fixed_min"][:, 0], rtol=0, atol=6e-6)
    standardized = (seed - scales["median"]) / scales["iqr"]
    scores["normalized_mean"] = np.column_stack((standardized.mean(axis=1), calls[:, 1:]))
    scores["normalized_min"] = np.column_stack((standardized.min(axis=1), calls[:, 1:]))
    return scores


def sorted_marks(official, calls, events, transform):
    world = transform(calls[:, 1], calls[:, 2])
    marks, merged = official(events, [(float(s), p, 0) for s, p in zip(calls[:, 0], world, strict=True)])
    assert merged == 0 and len(marks) == len(calls)
    return marks


def summarize(rows, ships, area, *, conservative=False):
    ranking = sorted((t for scope in rows.values() for t in scope), key=lambda t: -t[0])
    values = np.asarray([x[0] for x in ranking])
    labels = np.asarray([x[1] for x in ranking])
    close = np.flatnonzero(np.r_[values[:-1] != values[1:], True])
    tp = np.cumsum(labels == "tp")[close]
    fp = np.cumsum(np.isin(labels, EXTRA + (("ignored",) if conservative else ())))[close]
    allowed = (1000 * fp <= area)
    strict = allowed & (tp > 0) & (tp >= 9 * fp)
    recall = 5 * tp >= 4 * ships

    def choose(indices, criterion):
        return None if not len(indices) else float(values[close[indices[np.argmax(criterion[indices])]]])

    return dict(cal_best_f1=choose(np.arange(len(close)), 2 * tp / (ships + tp + fp)),
                cal_strict=choose(np.flatnonzero(strict), tp),
                cal_recall80=choose(np.flatnonzero(recall), -fp),
                area=choose(np.flatnonzero(allowed), tp),
                area_precision90=choose(np.flatnonzero(strict), tp),
                all=float(values[-1]))


def snapshot(rows, cut, ships, area, *, conservative=False):
    if cut is None:
        return None
    day_counts = {day: dict(Counter(k for s, k in r if s >= cut)) for day, r in rows.items()}
    totals = Counter()
    for r in day_counts.values():
        totals.update(r)
    true = totals["tp"]
    extra = sum(totals[k] for k in EXTRA) + (totals["ignored"] if conservative else 0)
    return dict(threshold=cut, tp=true, fp=extra, precision=true / (true + extra) if true + extra else None,
                recall=true / ships, extra_per_1000_km2=1000 * extra / area, breakdown=dict(totals), days=day_counts,
                accepted=bool(5 * true >= 4 * ships and true >= 9 * extra and 1000 * extra <= area))


def calibrate(data, project, scratch, output):
    from early_reference import references
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    scales = early_scales(data)
    rows = {key: {} for key in METHODS}
    role_counts, grid_checks, reference_grid_verification = {}, {}, {}
    for day in EARLY:
        events, transform = references(project, data, day)
        role_counts[day] = dict(Counter(role for role, _ in events))
        reference_grid_verification[day] = transform.verification
        for role in ("ship", "nonship"):
            assert role_counts[day][role] == EARLY_ROLES[day][role]
        for name, calls in read_scores(data, scratch, day, "full", scales).items():
            rows[name][day] = sorted_marks(mark_scene, calls, events, transform)
        grid_checks[day] = audit.read(scratch / f"{day}_receipt.json")
    n = sum(x["ship"] for x in role_counts.values())
    modes = ("cal_best_f1", "cal_strict", "cal_recall80")
    output_by_policy = {}
    official = audit.read(PUBLIC / "dense_polar_channels" / "calibration.json")["aligned"]["locked"]
    for policy, conservative in (("published_accounting", False), ("count_ignored_as_extra", True)):
        output_by_policy[policy] = {}
        for key, vals in rows.items():
            cuts = summarize(vals, n, EARLY_AREA, conservative=conservative)
            stat = {m: snapshot(vals, cuts[m], n, EARLY_AREA, conservative=conservative) for m in modes}
            output_by_policy[policy][key] = stat
            if key == "mean" and not conservative:
                for m, result in stat.items():
                    assert result["threshold"] == official[m]["threshold"]
                    assert result["breakdown"] == official[m]["breakdown"]
    save(output, dict(ships=n, area_km2=EARLY_AREA, role_counts=role_counts,
                      original_expected_role_counts=EARLY_ROLES,
                      original_calibration_operating_vectors_reproduced=True,
                      per_seed_normalization=scales,
                      all_role_counts_match=(role_counts == EARLY_ROLES),
                      reference_grid_verification=reference_grid_verification,
                      blind_inference_checks=grid_checks, models=output_by_policy))


def late_entries(data, project, day, scope):
    mean, _ = original_seed_readout(data, day, "full")
    origin = audit.origin(data, day, mean)
    ref = audit.references(project, data, day, origin)[scope]

    def transform(r, c):
        calls = np.column_stack((np.zeros_like(r), r, c))
        return audit.inverse_utm(audit.points(calls, origin))

    return ref, transform, origin


def replay(data, project, scratch, calibration, output):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene
    cfg_bytes = audit.ordinary(calibration).read_bytes()
    cfg = json.loads(cfg_bytes)
    scales = cfg["per_seed_normalization"]
    checks = {}
    for day in audit.DAYS:
        checks[day] = audit.read(scratch / f"{day}_receipt.json")

    archived = audit.read(PUBLIC / "rd_area_tail_calibration" / "pooled.json")
    report = {}
    for scope, (area, ships) in SCOPES.items():
        rx = {key: {} for key in METHODS}
        scenes, counters = {key: {} for key in METHODS}, {}
        tagged = {key: {} for key in METHODS}
        for day in audit.DAYS:
            events, transform, origin = late_entries(data, project, day, scope)
            counters[day] = dict(Counter(role for role, _ in events))
            for method, arr in read_scores(data, scratch, day, scope, scales).items():
                rx[method][day] = sorted_marks(mark_scene, arr, events, transform)
                scene = scene_for(arr, events, origin)
                scenes[method][day] = scene
                tagged[method][day] = scene.mark(arr)
                assert rx[method][day] == [row[:2] for row in tagged[method][day]]
        assert sum(y["ship"] for y in counters.values()) == ships
        methods = {}
        points = ("cal_recall80", "cal_strict")
        base = {}
        ordinary = cfg["models"]["published_accounting"]["mean"]
        for point in points:
            _, base[point] = snapshot_with_ids(tagged["mean"], scenes["mean"], ordinary[point]["threshold"])
        for name, rows in rx.items():
            late = summarize(rows, ships, area)
            measures = {x: snapshot(rows, late[x], ships, area) for x in ("cal_recall80", "area", "area_precision90", "all")}
            bounds = {}
            for day, scene in scenes[name].items():
                whole = {day: {"rows": set(range(len(scene.neighbors))), "hits": set()}}
                counts = union_capacity([whole], {day: scene})[day]
                bounds[day] = dict(maximum_one_to_one=counts["label_guided_matching_ceiling"],
                                   references_without_candidate=len(scene.ship_ids-scene.potential(whole[day]["rows"])))
            deployed = {}
            for policy, arms in cfg["models"].items():
                deployed[policy] = {k: (None if v is None else snapshot(rows, v["threshold"], ships, area))
                                    for k, v in arms[name].items()}
            if name == "mean":
                expected = archived[audit.SCOPES[scope]]["models"]["ordinary"]
                for key, point in deployed["published_accounting"].items():
                    assert point["breakdown"] == expected["locked"][key]["breakdown"]
                assert measures["cal_recall80"]["fp"] == expected["ranking"]["first_group_at_recall80"]["fp"]
                assert measures["area"]["tp"] == expected["ranking"]["max_tp_at_area_budget"]
            movement = {}
            for point in points:
                item = deployed["published_accounting"][point]
                if item is not None:
                    _, selected = snapshot_with_ids(tagged[name], scenes[name], item["threshold"])
                    # Reference order is identical across methods for each date and scope.
                    movement[point] = turnover(base[point], selected, scenes[name])
                    # Within-method row indices differ when a method reselects peaks.
                    for entry in movement[point].values():
                        for field in ("extra_retained", "extra_removed", "extra_added"):
                            del entry[field]
            methods[name] = dict(locked=deployed, retrospective=measures, geometric=bounds,
                                 ship_turnover_at_july_lock=movement)
        report[scope] = dict(area_km2=area, ships=ships, extra_budget=int(area//1000),
                             references_by_day=counters, methods=methods)
    save(output, dict(formal_confirmation_scored=False, new_training=False,
                      calibration_sha256=hashlib.sha256(cfg_bytes).hexdigest(),
                      blind_inference_checks=checks, results=report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("calibrate", "replay"))
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    p.add_argument("scratch", type=Path)
    p.add_argument("calibration", type=Path)
    p.add_argument("replay_output", type=Path, nargs="?")
    a = p.parse_args()
    if a.stage == "calibrate":
        calibrate(a.data, a.project, a.scratch, a.calibration)
    else:
        if a.replay_output is None:
            p.error("replay_output is required for replay")
        replay(a.data, a.project, a.scratch, a.calibration, a.replay_output)

