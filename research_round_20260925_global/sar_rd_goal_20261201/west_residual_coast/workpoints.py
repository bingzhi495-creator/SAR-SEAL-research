"""Freeze shoreline corrections in July and replay unchanged late search domains."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_facility_conditional"))
from experiment import choose
from history import two_dates
from model import EARLY, apply, audit
from inputs import references, sphere
from study import EXPECTED_TRAIN_AND_LOCK, RAW, SCOPES, STRICT, earlier_score, original
from study import save, scene_for, track_alerts, turnover
sys.path.insert(0, str(PUBLIC))
from focused_teacher_hard_pairs.study import exclusive, group_pairs, ranking

MODES = ("cal_strict", "cal_recall80")
WIDTHS = (0., .5, 1., 2., 4.)
FIXED = 2.


def evidence(data, day, scope, optical):
    root = data / HERE.name
    with np.load(audit.ordinary(root / f"{day}_coast.npz"), allow_pickle=False) as src:
        calls, fine, coarse = [src[f"{scope}_{k}"] for k in ("calls", "gshhg_signed_m", "ne_signed_m")]
    with np.load(audit.ordinary(root / f"{day}_rd_template.npz"), allow_pickle=False) as src:
        np.testing.assert_array_equal(calls, src[f"{scope}_calls"])
        measured, gain, correction = (src[f"{scope}_{k}"] for k in ("ready", "gain", "penalty"))
    n = len(calls)
    coverage = dry = confirmed = np.zeros(n, dtype=bool)
    if optical:
        with np.load(audit.ordinary(root / f"{day}_optical.npz"), allow_pickle=False) as src:
            np.testing.assert_array_equal(calls, src[f"{scope}_calls"])
            count = src[f"{scope}_annual_clear_count"]
            frequency = src[f"{scope}_annual_frequency"]
        assert count.shape == frequency.shape == (n, 5)
        observed = (count >= 5) & np.isfinite(frequency)
        dry_cell = observed & (frequency <= .05)
        coverage = observed[:, 0]
        dry = dry_cell[:, 0] & (dry_cell.sum(axis=1) >= 3)
        confirmed = dry & (fine < 0.)
    info = dict(calls=calls, fine=fine, coarse=coarse, measured=measured, gain=gain,
                correction=correction, optical_covered=coverage, optical_dry=dry, confirmed_dry=confirmed)
    return info


def rule_set(info, optical):
    coarse, fine, q = (info[k] for k in ("coarse", "fine", "correction"))
    options = {"ne_near": np.maximum(0., 1. - abs(coarse) / 200.),
               "gshhg_near": np.maximum(0., 1. - abs(fine) / 200.),
               "shore_template": q[:, 0], "rotated_template": q[:, 1],
               "history_and_shore_template": q[:, 0]}
    if optical:
        options["optically_confirmed_dry"] = info["confirmed_dry"] * np.clip(.35 - fine / 120., 0., 1.)
    return options


def adjust(info, rule, history, arm, width):
    calls = info["calls"]
    if arm in ("land_60m", "history_and_land_60m"):
        allowed = info["fine"] > -60.
        return calls[allowed & ~history] if arm == "history_and_land_60m" else calls[allowed]
    if arm == "history":
        return calls[~history]
    if arm == "original":
        return calls
    result = apply(calls, rule[arm], width)
    return result[~history] if arm == "history_and_shore_template" else result


def summarize(info):
    return dict(candidates=len(info["calls"]), gshhg_deep_land=int((info["fine"] <= -60.).sum()),
                gshhg_land=int((info["fine"] < 0.).sum()), gshhg_near=int((abs(info["fine"]) <= 180.).sum()),
                fitted_common=int(info["measured"].sum()),
                positive_corrections=tuple(map(int, (info["correction"] > 0.).sum(0))),
                optical_clear=int(info["optical_covered"].sum()), optical_dry=int(info["optical_dry"].sum()),
                corroborated_gshhg_dry=int(info["confirmed_dry"].sum()))


def calibrate(data, project, out, optical):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    n, area = EXPECTED_TRAIN_AND_LOCK
    notes, rows = {}, {}
    for day in EARLY:
        info = evidence(data, day, "full", optical)
        events, grid = references(project, data, day)
        calls = info["calls"]
        np.testing.assert_array_equal(calls, original(data, day, "full"))
        coordinates = sphere(calls, grid)
        positions = dict(zip(map(tuple, calls[:, 1:]), coordinates, strict=True))
        history = two_dates(project, coordinates)
        options = rule_set(info, optical)
        widths = {"original": (0.,), "land_60m": (0.,), "history": (0.,),
                  **{arm: WIDTHS for arm in options}}
        notes[day] = dict(references=dict(Counter(k for k, _ in events)), geometry=summarize(info))
        for arm, amounts in widths.items():
            for w in amounts:
                chosen = adjust(info, options, history, arm, w)
                observations, merged = mark_scene(events, [(float(s), positions[r, c], 0) for s, r, c in chosen])
                assert len(observations) == len(chosen) and not merged
                rows.setdefault(arm, {}).setdefault(w, {})[day] = observations
    assert sum(x["references"]["ship"] for x in notes.values()) == n
    locks, trials = {}, {}
    for name, by_width in rows.items():
        attempts = []
        for amount, bank in by_width.items():
            cuts = earlier_score.summarize(bank, n, area)
            points = {mode: earlier_score.snapshot(bank, cuts[mode], n, area) for mode in MODES}
            attempts.append(dict(strength=amount, **points))
        if name == "history_and_shore_template":
            locks[name] = {}
            for m in MODES:
                w = locks["shore_template"][m]["strength"]
                point = next(item[m] for item in attempts if item["strength"] == w)
                locks[name][m] = dict(strength=w, point=point)
        else:
            locks[name] = {mode: choose(attempts, mode) for mode in MODES}
        trials[name] = attempts
    old = audit.read(PUBLIC / "dense_polar_channels/calibration.json")["aligned"]["locked"]
    for m in MODES:
        for key in ("threshold", "breakdown"):
            assert locks["original"][m]["point"][key] == old[m][key]
    save(out, dict(optical_annual_enabled=optical, area_km2=area, ships=n, notes=notes, trials=trials,
                   locks=locks, late_labels_before_freeze=False, formal_confirmation_scored=False))


def shape_audit(scene, info, ref, origin):
    calls, ready, gain, q = (info[k] for k in ("calls", "measured", "gain", "correction"))
    rows, ship = exclusive(calls, ref, origin)
    p, n = group_pairs(calls[rows, 0], ship, ready[rows], .15)
    contrasts = {arm: ranking(-q[:, col], rows[p], rows[n]) for col, arm in enumerate(("actual", "rotation"))}
    role_counts = {}
    for score, role, _, idx in scene.mark(calls):
        if score < RAW:
            continue
        subgroup = role_counts.setdefault(role, Counter())
        subgroup["all"] += 1
        subgroup["gshhg_land"] += int(info["fine"][idx] < 0.)
        subgroup["optical_covered"] += int(info["optical_covered"][idx])
        subgroup["optical_dry"] += int(info["optical_dry"][idx])
        subgroup["confirmed_dry"] += int(info["confirmed_dry"][idx])
        if ready[idx]:
            subgroup["template_common"] += 1
            subgroup["better_actual_gain"] += int(gain[idx, 0] > gain[idx, 1] + 1e-7)
            subgroup["better_rotated_gain"] += int(gain[idx, 1] > gain[idx, 0] + 1e-7)
            subgroup["positive_actual_penalty"] += int(q[idx, 0] > 0.)
            subgroup["positive_rotated_penalty"] += int(q[idx, 1] > 0.)
    return dict(original_high_recall={k: dict(v) for k, v in role_counts.items()},
                matched_near_score_known_pairs=len(p), supported_known_ship=int((ship & ready[rows]).sum()),
                supported_known_nonship=int((~ship & ready[rows]).sum()), oriented=contrasts)


def replay(data, project, lock_path, out):
    raw_lock = audit.ordinary(lock_path).read_bytes()
    lock = audit.read(lock_path)
    assert not lock["late_labels_before_freeze"]
    optical = lock["optical_annual_enabled"]
    all_results = {}
    for scope, (area, ships) in SCOPES.items():
        scenes, features, notes = {}, {}, {}
        for day in audit.DAYS:
            info = evidence(data, day, scope, optical)
            calls = info["calls"]
            np.testing.assert_array_equal(calls, original(data, day, scope))
            origin = audit.origin(data, day, original(data, day, "full"))
            events = audit.references(project, data, day, origin)[scope]
            scene = scene_for(calls, events, origin)
            scenes[day] = scene
            flags = two_dates(project, scene.positions)
            features[day] = info, rule_set(info, optical), flags
            notes[day] = dict(coverage=summarize(info), diagnostic=shape_audit(scene, info, events, origin))
        assert sum(len(x.ship_ids) for x in scenes.values()) == ships
        raw = {day: scene.mark(features[day][0]["calls"]) for day, scene in scenes.items()}
        _, original_hits = track_alerts(raw, scenes, RAW)
        results = {}
        for arm, locks in lock["locks"].items():
            cache = {}
            found, same_cut, rec = {}, {}, {}

            def observations(width):
                if width not in cache:
                    cache[width] = {day: scenes[day].mark(adjust(info, r, history, arm, width))
                                    for day, (info, r, history) in features.items()}
                return cache[width]

            def without_ids(rows):
                return {k: [row[:2] for row in z] for k, z in rows.items()}

            for m, entry in locks.items():
                w, point = entry["strength"], entry["point"]
                collection = observations(w)
                rows = without_ids(collection)
                cut = None if point is None else point["threshold"]
                found[m] = earlier_score.snapshot(rows, cut, ships, area)
                same_cut[m] = earlier_score.snapshot(rows, RAW if m == MODES[1] else STRICT, ships, area)
                if m == MODES[1]:
                    _, selected = track_alerts(collection, scenes, cut)
                    rec = turnover(original_hits, selected, scenes)
                    thresholds = earlier_score.summarize(rows, ships, area)
                    retro = {k: earlier_score.snapshot(rows, thresholds[k], ships, area)
                             for k in ("cal_recall80", "area", "area_precision90")}
            fixed_rows = without_ids(observations(FIXED))
            equivalent = earlier_score.summarize(fixed_rows, ships, area)["cal_recall80"]
            results[arm] = dict(locked=found, by_original_cut=same_cut, retrospective=retro, turnover=rec,
                                a2_at_original_high=earlier_score.snapshot(fixed_rows, RAW, ships, area),
                                a2_at_equal_recall=earlier_score.snapshot(fixed_rows, equivalent, ships, area))
        old = audit.read(PUBLIC / "west_native_window_transfer/results.json")["scopes"][scope]["methods"]["original"]
        assert all(results["original"]["locked"][m] == old["locked"][m] for m in MODES)
        all_results[scope] = dict(ships=ships, area_km2=area, budget=int(area // 1000), notes=notes, methods=results)
    save(out, dict(lock_sha256=sha256(raw_lock).hexdigest(), scored_formal_confirmation=False,
                   original_search_geometry_unchanged=True, scopes=all_results))


def verify(data, project):
    lock = HERE / "lock.json"
    enabled = audit.read(lock)["optical_annual_enabled"]
    with TemporaryDirectory(prefix="rd_coast_check_") as t:
        a, b = (Path(t) / n for n in ("lock.json", "results.json"))
        calibrate(data, project, a, enabled)
        replay(data, project, a, b)
        checked = {}
        for p in (a, b):
            assert p.read_bytes() == (HERE / p.name).read_bytes()
            checked[p.name] = sha256(p.read_bytes()).hexdigest()
    optical_identity_checks = {}
    if enabled:
        for scope in SCOPES:
            optical_identity_checks[scope] = {}
            for day in audit.DAYS:
                info = evidence(data, day, scope, True)
                origin = audit.origin(data, day, original(data, day, "full"))
                truth = audit.references(project, data, day, origin)[scope]
                scene = scene_for(info["calls"], truth, origin)
                pure = scene.mark(info["calls"])
                r = rule_set(info, True)["optically_confirmed_dry"]
                corrected = scene.mark(apply(info["calls"], r, FIXED))
                old = {k for z, role, k, _ in pure if z >= RAW and role == "tp"}
                new = {k for z, role, k, _ in corrected if z >= RAW and role == "tp"}
                assert new == old
                optical_identity_checks[scope][day] = len(new)
    save(HERE / "verification.json", dict(replay_byte_identical=True, digests=checked,
                                          same_ships_at_fixed_optical_diagnostic=optical_identity_checks,
                                          formal_confirmation_scored=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("calibrate", "replay", "verify"))
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    p.add_argument("--without-optical", action="store_true")
    a = p.parse_args()
    lock = HERE / "lock.json"
    if a.step == "calibrate":
        calibrate(a.data, a.project, lock, not a.without_optical)
    elif a.step == "replay":
        replay(a.data, a.project, lock, HERE / "results.json")
    else:
        verify(a.data, a.project)
