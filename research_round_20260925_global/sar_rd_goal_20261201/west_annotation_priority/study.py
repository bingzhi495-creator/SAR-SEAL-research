"""Audit ideal label-review relief at fixed public historical alert ranks."""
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
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
EARLY = ("20200719", "20200724")
LATE = ("20200824", "20200910")
SCOPES = {
    "july_calibration": (1230.6768, 88, 71, 316),
    "late_full": (3207.8956, 165, 136, 631),
    "late_external": (410.9172, 32, 27, 59),
}
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
BANDS = ("within_280m", "280_to_1200m", "beyond_1200m")
TASK_CAPS = (1, 5, 10, 25, 50)
GROUP_RADIUS = 50.0


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")


def count_roles(roles):
    counted = Counter(roles)
    return {role: int(counted[role]) for role in ROLES}


def components(points):
    count = len(points)
    links = cKDTree(points).query_pairs(GROUP_RADIUS, output_type="ndarray")
    graph = coo_matrix((np.ones(len(links), dtype=bool), (links[:, 0], links[:, 1])),
                       shape=(count, count)).tocsr()
    _, labels = connected_components(graph, directed=False)
    groups = defaultdict(list)
    for i, label in enumerate(labels):
        groups[label].append(i)
    return tuple(np.asarray(group, dtype=int) for group in groups.values())


def proximity(positions, ships):
    meters, _ = cKDTree(ships).query(positions)
    return np.searchsorted((280., 1200.), meters, side="left")


def relief(group_votes):
    counts = np.asarray(sorted(group_votes, reverse=True), dtype=int)
    cumulative = np.cumsum(np.r_[0, counts])
    return {"eligible_groups": len(counts), "all_groups_relief": int(cumulative[-1]),
            "relief_by_groups_reviewed": {n: int(cumulative[min(n, len(counts))]) for n in TASK_CAPS}}


def proximity_and_review(positions, roles, dates, bands):
    groups = components(positions)
    if sum(map(len, groups)) != len(roles):
        raise ValueError("Every alert must belong to one spatial review group")
    max_diameter = 0.
    compositions = Counter()
    unique_day_compositions = Counter()
    date_coverage = Counter()
    anonymous_by_band = defaultdict(lambda: ([], []))
    for group in groups:
        local_dates = dates[group]
        local_roles = roles[group]
        local_bands = bands[group]
        unique_dates = set(local_dates)
        date_coverage[len(unique_dates)] += 1
        if len(group) > 1:
            max_diameter = max(max_diameter, float(pdist(positions[group]).max()))
        unknown = local_roles == "unmatched"
        if not unknown.any():
            continue
        key = "+".join(role for role in ROLES if role in local_roles)
        compositions[key] += 1
        if np.unique(local_dates[unknown]).size > 1:
            unique_day_compositions[key] += 1
        for band, name in enumerate(BANDS):
            in_band = unknown & (local_bands == band)
            if in_band.any():
                anonymous_by_band[name][0].append(int(in_band.sum()))
                anonymous_by_band[name][1].append(int(np.unique(local_dates[in_band]).size))
        anonymous_by_band["all"][0].append(int(unknown.sum()))
        anonymous_by_band["all"][1].append(int(np.unique(local_dates[unknown]).size))
    maximums = {}
    for name in ("all", *BANDS):
        every, once = anonymous_by_band[name]
        band_total = int((roles == "unmatched").sum()) if name == "all" else int(
            ((roles == "unmatched") & (bands == BANDS.index(name))).sum())
        if sum(every) != band_total:
            raise ValueError("Unknown alerts do not close after spatial deduplication")
        maximums[name] = {
            "all_unknown_alerts_per_group": relief(every),
            "at_most_one_unknown_alert_per_day_per_group": relief(once),
        }
    return {
        "all_alert_groups": len(groups),
        "all_high_alert_rows": len(roles),
        "groups_by_number_of_distinct_dates": dict(date_coverage),
        "group_maximum_diameter_m": round(max_diameter, 5),
        "unknown_group_role_compositions": dict(compositions),
        "groups_with_unknown_alerts_on_multiple_dates_by_role_composition": dict(unique_day_compositions),
        "best_case_review_relief": maximums,
        "roles_by_date_and_own_known_ship_distance": {
            str(day): {name: count_roles(roles[(dates == day) & (bands == band)])
                       for band, name in enumerate(BANDS)}
            for day in np.unique(dates)
        },
    }


def prefix_analysis(scored, target, cap):
    scores = np.array([x[0] for x in scored])
    roles = np.array([x[1] for x in scored])
    ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
    counted = {role: np.cumsum(roles == role) for role in ROLES}
    ship = counted["tp"]
    reached = ends[ship[ends] >= target]
    if not len(reached):
        raise ValueError("Existing candidate rank no longer reaches the reference goal")
    first = reached[0]
    result = {
        "first_prefix_at_target": {"alerts": int(first + 1), "threshold": float(scores[first]),
                                   "roles": {r: int(t[first]) for r, t in counted.items()}},
        "budget": cap, "known_ship_target": target,
    }
    for name, penalty_roles in (
        ("original", ("explicit_nonship", "unmatched", "duplicate")),
        ("all_unmatched_exempt", ("explicit_nonship", "duplicate")),
        ("only_explicit_nonship_charged", ("explicit_nonship",)),
    ):
        cumulative = sum(counted[role] for role in penalty_roles)
        affordable = ends[cumulative[ends] <= cap]
        result[name] = {
            "max_known_ships_at_budget": int(ship[affordable].max()) if len(affordable) else 0,
            "minimum_charged_for_target": int(cumulative[first]),
        }
    return result


def scene_data(scene, candidates, day, cut):
    marks = scene.mark(candidates)
    high = [row for row in marks if row[0] >= cut]
    indexed = [row[3] for row in high]
    coordinates = scene.positions[indexed]
    role = np.asarray([row[1] for row in high])
    if len(indexed) != np.count_nonzero(candidates[:, 0] >= cut) or len(indexed) != len(set(indexed)):
        raise ValueError("Original fixed threshold or candidate deduplication failed")
    near = proximity(coordinates, np.asarray([scene.events[i][1] for i in sorted(scene.ship_ids)]))
    return (len(scene.ship_ids), marks, (coordinates, role, np.repeat(day, len(role)), near))


def pool(scope, collection):
    area, expected_ship, expected_matched, expected_extra = SCOPES[scope]
    denominator = sum(frame[0] for frame in collection)
    pooled = tuple(np.concatenate(array) for array in zip(*(frame[2] for frame in collection), strict=True))
    counts = count_roles(pooled[1])
    actual_extra = sum(counts[role] for role in ("explicit_nonship", "unmatched", "duplicate"))
    if (denominator, counts["tp"], actual_extra) != (expected_ship, expected_matched, expected_extra):
        raise ValueError(f"Original registered area or 200 m baseline changed in {scope}: {counts}")
    ranking = sorted((row for frame in collection for row in frame[1]), key=lambda row: -row[0])
    cap = int(area // 1000)
    target = (4 * denominator + 4) // 5
    irreversible = counts["explicit_nonship"] + counts["duplicate"]
    return {
        "known_ship_references": denominator,
        "observed_area_km2": area,
        "fixed_high": {
            "roles": counts,
            "baseline_charged": actual_extra,
            "max_possible_relief_from_unmatched": counts["unmatched"],
            "charged_after_all_unknown_exempted": irreversible,
            "still_over_budget_after_all_unknown_exempted": max(0, irreversible - cap),
        },
        "fixed_high_spatial_review": proximity_and_review(*pooled),
        "original_rank_prefix_analysis": prefix_analysis(ranking, target, cap),
    }, pooled


def self_check():
    # Three rows joined by short edges cover a footprint beyond 50 m.
    xy = np.column_stack(([0., 49., 98., 200.], np.zeros((4, 2))))
    roles = np.array(["unmatched", "unmatched", "unmatched", "explicit_nonship"])
    days = np.array(["a", "a", "b", "b"])
    summary = proximity_and_review(xy, roles, days, np.array([0, 0, 0, 2]))
    assert summary["all_alert_groups"] == 2 and summary["group_maximum_diameter_m"] == 98.
    all_relief = summary["best_case_review_relief"]["all"]
    assert all_relief["all_unknown_alerts_per_group"]["relief_by_groups_reviewed"][1] == 3
    assert all_relief["at_most_one_unknown_alert_per_day_per_group"]["relief_by_groups_reviewed"][1] == 2
    tie = [(5., "tp"), (5., "explicit_nonship"), (4., "tp")]
    assert prefix_analysis(tie, 1, 0)["original"]["max_known_ships_at_budget"] == 0


def run(project, data, output):
    self_check()
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    engine = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter" / "rd_filter.py"))).engine
    cutoff = load(PUBLIC / "west_july_association_radius" / "lock.json")
    cut = cutoff["fixed_cuts"]["high"]
    requests = [(d, "full") for d in (*EARLY, *LATE)] + [(d, "sub") for d in LATE]
    rows = {(day, scope): engine.original(data, day, scope) for day, scope in requests}
    hashes = {f"{day}/{scope}": sha256(np.asarray(calls, dtype="<f8").tobytes()).hexdigest()
              for (day, scope), calls in rows.items()}
    if ({day: hashes[f"{day}/full"] for day in EARLY} != cutoff["candidate_digest"]
            or sum(len(rows[day, "full"]) for day in LATE) != 30606):
        raise ValueError("Candidate bank disagrees with registered counts or hash")
    write(output / "lock.json", {
        "protocol_sha256": digest(HERE / "PROTOCOL_ZH.md"),
        "high_score_threshold": cut,
        "candidate_sha256": hashes,
        "scope_reference_or_geometry_read_before_lock": False,
        "association_radius_m": 200,
        "review_spatial_edge_m": GROUP_RADIUS,
        "formal_confirmation_scored": False,
    })
    frames = defaultdict(list)
    for day in EARLY:
        base = rows[day, "full"]
        truth, grid = engine.references(project, data, day)
        scene, _ = engine.scene(base, engine.sphere(base, grid), truth)
        frames["july_calibration"].append(scene_data(scene, base, day, cut))
    subset_checks = {}
    for day in LATE:
        base = rows[day, "full"]
        origin = engine.audit.origin(data, day, base)
        references = engine.audit.references(project, data, day, origin)
        full_index = {(row, col): score for score, row, col in base}
        absent_in_full = [score for score, row, col in rows[day, "sub"] if (row, col) not in full_index]
        inconsistent = [
            (row, col) for score, row, col in rows[day, "sub"]
            if (row, col) in full_index and full_index[row, col] != score
        ]
        if inconsistent or any(score >= cut for score in absent_in_full):
            raise ValueError("A shared location changed score, or a holdout high alert is absent in full scope")
        subset_checks[day] = {
            "shared_candidate_count": len(rows[day, "sub"]) - len(absent_in_full),
            "holdout_only_candidate_count_below_high": len(absent_in_full),
            "all_shared_candidate_scores_equal": True,
            "all_holdout_high_candidates_present_in_full": True,
        }
        for scope, out in (("full", "late_full"), ("sub", "late_external")):
            subset = rows[day, scope]
            scene = engine.scene_for(subset, references[scope], origin)
            frames[out].append(scene_data(scene, subset, day, cut))
    report, pooled = {}, {}
    for scope, frame in frames.items():
        report[scope], pooled[scope] = pool(scope, frame)
        row = report[scope]
        print(scope, row["fixed_high"], row["original_rank_prefix_analysis"], flush=True)
    four_day = (np.concatenate(pair) for pair in zip(pooled["july_calibration"], pooled["late_full"], strict=True))
    write(output / "results.json", {
        "scopes": report,
        "independently_suppressed_geographic_holdout_selectors": subset_checks,
        "all_four_dates_excluding_duplicate_holdout_copy": proximity_and_review(*four_day),
        "formal_confirmation_scored": False,
        "unknown_alerts_serve_as_confirmed_nonships": False,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        self_check()
        print("Synthetic spatial grouping, cost support and complete score ties: passed")
    elif args.verify:
        with TemporaryDirectory(prefix="annotation_verification_", dir=HERE) as temp:
            replay = Path(temp)
            run(args.project, args.data, replay)
            names = ("lock.json", "results.json")
            if any((replay / n).read_bytes() != (HERE / n).read_bytes() for n in names):
                raise ValueError("Independent rerun differs")
        write(HERE / "verification.json", {
            "byte_identical_independent_rerun": True,
            "synthetic_controls_passed": True,
            "file_sha256": {name: digest(HERE / name) for name in (*names, "study.py")},
        })
    else:
        run(args.project, args.data, HERE)


if __name__ == "__main__":
    main()
