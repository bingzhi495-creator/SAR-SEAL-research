"""Measure current and earlier reference-center rejection on ordinary West grids."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
LATE = ("20200824", "20200910")
SOURCE_DATES = dict(zip(LATE, ("20200724", "20200824"), strict=True))
SCOPES = {"full": (165, 3, 136, 631), "sub": (32, 0, 27, 59)}
RADII = (50, 100, 200)
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
EXTRAS = ("explicit_nonship", "unmatched", "duplicate")
SHIFT_EAST = 600.


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")


def role_totals(marks):
    counts = Counter(row[1] for row in marks)
    return {role: counts[role] for role in ROLES}


def resolve(refs, positions):
    """Nearest nonship, second nonship, and nearest ship or uncertain reference."""
    neg = np.array([point for role, point in refs if role == "nonship"]).reshape(-1, 3)
    other = np.array([point for role, point in refs if role != "nonship"]).reshape(-1, 3)
    dist = cKDTree(neg).query(positions, k=2)[0]
    guarded = cKDTree(other).query(positions)[0]
    return dist[:, 0], dist[:, 1], guarded


def veto_mask(distances, radius, protect):
    first, second, other = distances
    valid = first <= radius
    if protect:
        valid &= (second > 200.) & (other > 200.)
    return valid


def lonlat(points):
    x, y, z = points.T
    return np.rad2deg(np.arctan2(y, x)), np.rad2deg(np.arctan2(z, np.hypot(x, y)))


def observed(positions_projected, origin, day, data, reference):
    early = day == SOURCE_DATES[LATE[0]]
    archive = "dense_polar_channels" if early else "dense_later_replay"
    folder = data / archive / day
    tiles = set(load(reference.ordinary(folder / "grid.json"))["files"])
    size, guard = reference.BLOCK, reference.GUARD
    cols, rows = np.floor((positions_projected - origin) / [20., -20.]).astype(int).T
    row_in, col_in = rows % size, cols % size
    pending = defaultdict(list)
    for index, (row, col) in enumerate(zip(rows, cols, strict=True)):
        if early and (not guard <= row_in[index] < size - guard or not guard <= col_in[index] < size - guard):
            continue
        ir, ic = row // size, col // size
        if early and int.from_bytes(sha256(f"{day}/{ir}/{ic}".encode()).digest()[:4], "big") % 3:
            continue
        name = f"{ir * size}_{ic * size}.npz"
        if name in tiles:
            pending[name].append(index)
    support = np.zeros(len(rows), dtype=bool)
    for name, indexes in pending.items():
        with np.load(reference.ordinary(folder / name), allow_pickle=False) as tile:
            row, col = tile["offset"]
            support[indexes] = tile["domain"][rows[indexes] - row, cols[indexes] - col]
    return support


def earlier_support(data, reference, source_day, source_zone, source_origin, positions):
    placed = reference.utm(*lonlat(positions), source_zone)
    shifted = placed + [SHIFT_EAST, 0.]
    # Round trip the unshifted projection to check order and units before using the control.
    returned = reference.inverse_utm(placed, source_zone)
    round_trip_m = np.linalg.norm(reference.xyz(returned[:, 1], returned[:, 0]) - positions, axis=1)
    if len(round_trip_m) and round_trip_m.max() > .01:
        raise ValueError("Cannot verify the prior projected shift coordinates")
    displaced = reference.inverse_utm(shifted, source_zone)
    control = reference.xyz(displaced[:, 1], displaced[:, 0])
    available = observed(placed, source_origin, source_day, data, reference)
    offset_available = observed(shifted, source_origin, source_day, data, reference)
    return available, offset_available, control


def snapshot(collections, cuts):
    result = {}
    for name, threshold in cuts.items():
        roles = role_totals(row for rows in collections.values() for row in rows if row[0] >= threshold)
        result[name] = {"roles": roles, "charged_extras": sum(roles[role] for role in EXTRAS)}
    return result


def read_curve(collections, ship_count, cap):
    all_marks = sorted((row for rows in collections.values() for row in rows), key=lambda row: -row[0])
    roles = np.array([row[1] for row in all_marks])
    scores = np.array([row[0] for row in all_marks])
    ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
    cumulative = {r: np.cumsum(roles == r) for r in ROLES}
    cost = sum(cumulative[r] for r in EXTRAS)
    tp = cumulative["tp"]
    target = (4 * ship_count + 4) // 5
    within = ends[cost[ends] <= cap]
    within_precise = within[tp[within] >= 9 * cost[within]]
    reached = ends[tp[ends] >= target]
    return {
        "known_ship_target": target,
        "max_known_ships_at_area_budget": int(tp[within].max()) if len(within) else 0,
        "max_known_ships_at_area_budget_and_precision90": int(tp[within_precise].max()) if len(within_precise) else 0,
        "first_target_charged_extras": int(cost[reached[0]]) if len(reached) else None,
        "first_target_roles": ({r: int(t[reached[0]]) for r, t in cumulative.items()} if len(reached) else None),
    }


def day_frames(engine, reference, data, work, scope, rows, cuts):
    predictions = {}
    evidence = {}
    for day in LATE:
        candidates = rows[day, scope]
        source_day = SOURCE_DATES[day]
        origin = work[day][1]
        refs = work[day][0][scope]
        prior_refs, prior_origin, prior_zone = work[source_day]
        scene = engine.scene_for(candidates, refs, origin)
        marks = scene.mark(candidates)
        available, offset_available, control = earlier_support(
            data, reference, source_day, prior_zone, prior_origin, scene.positions)
        common = available & offset_available
        own = resolve(refs, scene.positions)
        prior = resolve(prior_refs["full"], scene.positions)
        shifted = resolve(prior_refs["full"], control)
        rows_at_high = [row for row in marks if row[0] >= cuts["high"]]
        high_ids = {row[2] for row in rows_at_high if row[1] == "tp"}
        predictions[day] = {"original": marks}
        evidence[day] = {
            "known_ship_references": len(scene.ship_ids),
            "source_day": source_day,
            "source_explicit_nonship_references": sum(role == "nonship" for role, _ in prior_refs["full"]),
            "current_explicit_nonship_references": sum(role == "nonship" for role, _ in refs),
            "single_placement_supported_high_alerts": {
                key: sum(bool(mask[row[3]]) for row in rows_at_high)
                for key, mask in (("same_location", available), ("east_offset", offset_available))
            },
            "conditioning_high_roles": role_totals(row for row in rows_at_high if common[row[3]]),
            "removed_at_fixed_high": {},
        }
        for name, distances, support in (
            ("same_date", own, np.ones(len(candidates), dtype=bool)),
            ("past_date", prior, common),
            ("past_fixed_shift", shifted, common),
        ):
            for radius in RADII:
                for guarded in (False, True):
                    rule = f"{name}_{'unique_protected' if guarded else 'any_nonship'}_{radius}"
                    veto = support & veto_mask(distances, radius, guarded)
                    kept_marks = scene.mark(candidates[~veto])
                    predictions[day][rule] = kept_marks
                    observed_ids = {row[2] for row in kept_marks if row[0] >= cuts["high"] and row[1] == "tp"}
                    deleted = role_totals(row for row in rows_at_high if veto[row[3]])
                    if guarded and name == "same_date" and (deleted["tp"] or deleted["duplicate"]
                                                             or deleted["ignored"] or deleted["unmatched"]):
                        raise ValueError("Same-date attribution admitted a conflicting role")
                    evidence[day]["removed_at_fixed_high"][rule] = {
                        "original_roles_of_removed_alerts": deleted,
                        "original_known_ships_lost": len(high_ids - observed_ids),
                        "new_known_ships_after_rematching": len(observed_ids - high_ids),
                    }
    return predictions, evidence


def synthetic_check():
    refs = [("nonship", np.array([0., 0., 0.])), ("nonship", np.array([250., 0., 0.])),
            ("ship", np.array([0., 50., 0.]))]
    points = np.array([[0., 0., 0.], [125., 0., 0.], [250., 0., 0.], [249., 0., 0.]])
    distances = resolve(refs, points)
    np.testing.assert_array_equal(veto_mask(distances, 50, False), [True, False, True, True])
    np.testing.assert_array_equal(veto_mask(distances, 50, True), [False, False, True, True])
    tie = {"d": [(2., "tp"), (2., "explicit_nonship"), (1., "tp")]}
    assert read_curve(tie, 2, 0)["max_known_ships_at_area_budget"] == 0


def run(project, data, output):
    synthetic_check()
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    reference = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_seed_consensus/early_reference.py")))
    engine = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter" / "rd_filter.py"))).engine
    cuts = load(PUBLIC / "west_july_association_radius" / "lock.json")["fixed_cuts"]
    rows = {(day, scope): engine.original(data, day, scope) for day in LATE for scope in SCOPES}
    hashes = {f"{day}/{scope}": sha256(np.asarray(calls, dtype="<f8").tobytes()).hexdigest()
              for (day, scope), calls in rows.items()}
    expected = load(PUBLIC / "west_annotation_priority" / "lock.json")["candidate_sha256"]
    if any(expected[case] != signature for case, signature in hashes.items()):
        raise ValueError("Both original proposal registries must reproduce exact ordinary inputs")
    write(output / "lock.json", {
        "protocol_sha256": digest(HERE / "PROTOCOL_ZH.md"),
        "candidate_sha256": hashes, "cuts": cuts, "radii_m": RADII,
        "reference_read_before_lock": False, "formal_confirmation_scored": False,
        "source_acquisitions": SOURCE_DATES, "matched_east_control_m": SHIFT_EAST,
    })
    july, grid = engine.references(project, data, "20200724")
    work = {"20200724": ({"full": july}, grid.origin, grid.zone)}
    for day in LATE:
        origin = engine.audit.origin(data, day, rows[day, "full"])
        work[day] = engine.audit.references(project, data, day, origin), origin, 31
    all_results = {}
    for scope, (ships, cap, base_tp, base_extra) in SCOPES.items():
        predictions, evidence = day_frames(engine, reference, data, work, scope, rows, cuts)
        methods = {}
        for method in predictions[LATE[0]]:
            scored = {day: values[method] for day, values in predictions.items()}
            methods[method] = {
                "fixed_cuts": snapshot(scored, cuts),
                "fixed_score_prefix": read_curve(scored, ships, cap),
            }
        base = methods["original"]["fixed_cuts"]["high"]
        if (base["roles"]["tp"], base["charged_extras"]) != (base_tp, base_extra):
            raise ValueError(f"Original fixed-high match or associations changed in {scope}")
        if sum(row["known_ship_references"] for row in evidence.values()) != ships:
            raise ValueError("Original independent ships changed")
        all_results[scope] = {"ship_references": ships, "charge_budget": cap,
                              "methods": methods, "known_role_detail_by_day": evidence}
        print(scope, {
            key: (report["fixed_cuts"]["high"]["roles"]["tp"], report["fixed_cuts"]["high"]["charged_extras"],
                  report["fixed_cuts"]["high"]["roles"]["explicit_nonship"])
            for key, report in methods.items()
        }, flush=True)
    write(output / "results.json", {
        "scopes": all_results, "nonship_rejection_requires_reference_location": True,
        "unknown_alerts_are_assumed_nonship": False, "formal_confirmation_scored": False,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        with TemporaryDirectory(prefix="west_veto_verify_", dir=HERE) as work:
            replay = Path(work)
            run(args.project, args.data, replay)
            files = ("lock.json", "results.json")
            if any((replay / name).read_bytes() != (HERE / name).read_bytes() for name in files):
                raise ValueError("Independent rerun changed output bytes")
        write(HERE / "verification.json", {
            "byte_identical_independent_replay": True, "synthetic_controls_passed": True,
            "file_sha256": {name: digest(HERE / name) for name in (*files, "study.py")},
        })
    else:
        run(args.project, args.data, HERE)


if __name__ == "__main__":
    main()
