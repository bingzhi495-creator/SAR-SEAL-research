"""Measure local label coverage and preserve original July RD ranks."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PREDECESSOR = PUBLIC / "west_july_association_radius"
REFERENCE = PUBLIC / "west_seed_consensus" / "early_reference.py"
DAYS = ("20200719", "20200724")
RADII = (120, 160, 200, 240, 280)
BANDS = ((280, 600), (600, 1200))
ROLES = ("explicit_nonship", "unmatched")
CHARGED = (*ROLES, "duplicate")
STAGES = ("high_detected", "only_below_high", "high_competition", "no_old_neighbor")
EXPECTED_CELLS = dict(zip(DAYS, (833033, 2243659), strict=True))
MAX_SCORE_GAP = 0.15


def load(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def owner_and_band(tree, points):
    distances, owners = tree.query(points, k=2, distance_upper_bound=BANDS[-1][1] + 1)
    tie = np.isfinite(distances[:, 0]) & (distances[:, 0] == distances[:, 1])
    if np.any(tie):
        raise ValueError("Equidistant eligible ships would need a registered tie rule")
    band = np.full(len(points), -1, dtype=int)
    for index, (lower, upper) in enumerate(BANDS):
        band[(distances[:, 0] > lower) & (distances[:, 0] <= upper)] = index
    return owners[:, 0], band


def observed_area(reference, data, day, grid, tree):
    folder = data / "dense_polar_channels" / day
    names = load(reference.ordinary(folder / "grid.json"))["files"]
    if len(names) != len(set(names)):
        raise ValueError("Repeated domain tiles")
    by_ship = np.zeros((len(BANDS), tree.n), dtype=int)
    total = 0
    for name in names:
        origin = tuple(map(int, Path(name).stem.split("_")))
        if name != f"{origin[0]}_{origin[1]}.npz":
            raise ValueError("Invalid domain tile name")
        block = tuple(k // reference.BLOCK for k in origin)
        split_key = f"{day}/{block[0]}/{block[1]}".encode()
        if int.from_bytes(sha256(split_key).digest()[:4], "big") % 3:
            continue
        with np.load(reference.ordinary(folder / name), allow_pickle=False) as tile:
            sr, sc, height, width = tile["core"]
            r0, c0 = tile["offset"]
            if (r0 + sr, c0 + sc) != origin:
                raise ValueError("Tile filename disagrees with its core")
            r, c = np.nonzero(tile["domain"][sr:sr + height, sc:sc + width])
        r, c = r + origin[0], c + origin[1]
        guard, stop = reference.GUARD, reference.BLOCK - reference.GUARD
        valid = ((r % reference.BLOCK >= guard) & (r % reference.BLOCK < stop)
                 & (c % reference.BLOCK >= guard) & (c % reference.BLOCK < stop))
        total += int(valid.sum())
        owners, bands = owner_and_band(tree, grid(r[valid], c[valid]))
        eligible = bands >= 0
        np.add.at(by_ship, (bands[eligible], owners[eligible]), 1)
    if total != EXPECTED_CELLS[day]:
        raise ValueError(f"Unexpected fixed search area on {day}: {total}")
    return total, by_ship


def closest_score_pairing(scores, explicit, unknown):
    if not explicit or not unknown:
        return []
    distances = np.abs(scores[explicit, None] - scores[None, unknown])
    valid = distances <= MAX_SCORE_GAP
    # One disallowed entry must outweigh the cost of every possible valid edge.
    penalty = (1 + min(distances.shape)) * (1 + MAX_SCORE_GAP)
    i, j = linear_sum_assignment(np.where(valid, distances, penalty))
    return [(explicit[a], unknown[b], float(distances[a, b]))
            for a, b in zip(i, j, strict=True) if valid[a, b]]


def area_km2(cells):
    return round(float(cells) * 0.0004, 7)


def day_summary(day, rows, initial, tree, grid, reference, data, association, cuts):
    coordinates = initial.positions
    refs = np.asarray([p for _, p in initial.events])
    labels = []
    for radius in RADII:
        scene = association.modified_scene(initial, coordinates, refs, tree, radius)
        if radius == 200 and scene.neighbors != initial.neighbors:
            raise ValueError("Changed the original 200 m association")
        label = np.empty(len(rows), dtype="U17")
        for _, role, _, index in scene.mark(rows):
            label[index] = role
        labels.append(label)
    stable = {role: (np.stack(labels) == role).all(axis=0) for role in ROLES}
    marks = initial.mark(rows)
    high = rows[:, 0] >= cuts["high"]
    high_tp = {ref for score, role, ref, _ in marks if role == "tp" and score >= cuts["high"]}
    high_potential = initial.potential(np.flatnonzero(high))
    full_potential = initial.potential(range(len(rows)))
    ships = sorted(initial.ship_ids)
    stage = np.array([
        0 if i in high_tp else 1 if i in full_potential and i not in high_potential
        else 2 if i in high_potential else 3 for i in ships
    ])

    ship_tree = cKDTree(refs[ships])
    total, observed = observed_area(reference, data, day, grid, ship_tree)
    owners, bands = owner_and_band(ship_tree, coordinates)
    by_band = {}
    pair_groups = defaultdict(lambda: ([], []))
    for band, (lower, upper) in enumerate(BANDS):
        counts = np.zeros((2, len(ROLES), len(ships)), dtype=int)
        for role_i, role in enumerate(ROLES):
            for row_i in np.flatnonzero(stable[role] & (bands == band)):
                owner = owners[row_i]
                selected = int(high[row_i])
                counts[selected, role_i, owner] += 1
                pair_groups[(band, owner, selected)][role_i].append(row_i)
        band_key = f"{lower}_{upper}m"
        by_band[band_key] = {}
        for cohort in ("all", *STAGES):
            use = np.ones(len(ships), dtype=bool) if cohort == "all" else stage == STAGES.index(cohort)
            area = observed[band, use]
            scopes = {"high": counts[1][:, use], "below_high": counts[0][:, use],
                      "full": counts.sum(axis=0)[:, use]}
            role_coverage = {}
            for scope, n in scopes.items():
                role_coverage[scope] = {
                    "stable_explicit_nonship_candidates": int(n[0].sum()),
                    "stable_unmatched_candidates": int(n[1].sum()),
                    "ships_with_stable_explicit_nonship": int((n[0] > 0).sum()),
                    "ships_with_stable_unmatched": int((n[1] > 0).sum()),
                    "ships_with_both": int(((n[0] > 0) & (n[1] > 0)).sum()),
                }
            by_band[band_key][cohort] = {
                "known_ships": int(use.sum()),
                "ships_with_observed_area": int((area > 0).sum()),
                "observed_cells": int(area.sum()),
                "observed_area_km2": area_km2(area.sum()),
                "median_observed_area_per_ship_km2": area_km2(np.median(area)) if len(area) else None,
                "role_coverage": role_coverage,
            }
    pair_roles = {role: set() for role in ROLES}
    pair_scopes = {}
    for band, (lower, upper) in enumerate(BANDS):
        for high_status, scope in ((0, "below_high"), (1, "high")):
            pairs, owners_with_pairs = [], set()
            for (b, owner, selected), (explicit, unknown) in pair_groups.items():
                if (b, selected) == (band, high_status):
                    new = closest_score_pairing(rows[:, 0], explicit, unknown)
                    pairs.extend(new)
                    if new:
                        owners_with_pairs.add(owner)
            for i, j, _ in pairs:
                pair_roles["explicit_nonship"].add(i)
                pair_roles["unmatched"].add(j)
            pair_scopes[f"{lower}_{upper}m/{scope}"] = {
                "pairs": len(pairs), "ships_with_pairs": len(owners_with_pairs),
                "score_gap_median": float(np.median([d for _, _, d in pairs])) if pairs else None,
                "score_gap_maximum": max((d for _, _, d in pairs), default=None),
            }
    if len(pair_roles[ROLES[0]]) != len(pair_roles[ROLES[1]]) or len(pair_roles[ROLES[0]]) != sum(
            row["pairs"] for row in pair_scopes.values()):
        raise ValueError("A candidate was paired twice")
    return {
        "observed_search_cells": total,
        "observed_search_area_km2": area_km2(total),
        "known_ships_by_stage": {name: int((stage == i).sum()) for i, name in enumerate(STAGES)},
        "annulus_by_cohort": by_band,
        "score_matched_pairs": pair_scopes,
    }, marks, stable, pair_roles


def budget(days, cuts):
    marks = sorted(((score, role, day, index)
                    for day, (_, rows, _, _) in days.items()
                    for score, role, _, index in rows), key=lambda item: -item[0])
    score = np.array([s for s, _, _, _ in marks])
    roles = np.array([r for _, r, _, _ in marks])
    ends = np.flatnonzero(np.r_[score[:-1] != score[1:], True])
    high, strict = (int(np.count_nonzero(score >= cuts[name]) - 1) for name in ("high", "strict"))
    if high not in ends or strict not in ends:
        raise ValueError("Inherited cut divides an equal-score group")
    charged = np.isin(roles, CHARGED)
    ships = np.cumsum(roles == "tp")
    pairs, all_stable = {}, {}
    for target_role in ROLES:
        pairs[target_role] = np.array([idx in days[day][3][target_role] for _, _, day, idx in marks])
        all_stable[target_role] = np.array([days[day][2][target_role][idx] for _, _, day, idx in marks])
        if np.any(pairs[target_role] & ~all_stable[target_role]) or np.any(all_stable[target_role] & (roles != target_role)):
            raise ValueError("Virtual exemption does not have the named fixed role")
    masks = {
        "original": np.zeros(len(marks), dtype=bool),
        "paired_explicit_nonship_exempt": pairs["explicit_nonship"],
        "paired_stable_unmatched_exempt": pairs["unmatched"],
        "all_stable_explicit_nonship_exempt": all_stable["explicit_nonship"],
        "all_stable_unmatched_exempt": all_stable["unmatched"],
        "all_stable_explicit_and_unmatched_exempt": all_stable["explicit_nonship"] | all_stable["unmatched"],
    }
    result = {}
    for arm, exempt in masks.items():
        extra = np.cumsum(charged & ~exempt)
        within = ends[extra[ends] <= 1]
        need = ends[ships[ends] >= 71]
        result[arm] = {
            "fixed_strict_detected_ships": int(ships[strict]),
            "fixed_strict_charged_extras": int(extra[strict]),
            "fixed_high_detected_ships": int(ships[high]),
            "fixed_high_charged_extras": int(extra[high]),
            "fixed_high_alert_count": high + 1,
            "minimum_extras_for_71_ships": int(extra[need].min()) if len(need) else None,
            "max_ship_matches_at_1_extra": int(ships[within].max()) if len(within) else 0,
            "exempt_full_candidate_rows": int(exempt.sum()),
            "exempt_rows_at_fixed_high": int(exempt[:high + 1].sum()),
        }
    baseline = result["original"]
    expected = {
        "fixed_high_detected_ships": 71, "fixed_high_charged_extras": 316,
        "fixed_high_alert_count": 396, "fixed_strict_detected_ships": 2, "fixed_strict_charged_extras": 0,
    }
    if any(baseline[key] != value for key, value in expected.items()):
        raise ValueError(f"Fixed baseline changed: {baseline}")
    return result


def synthetic_check():
    scores = np.array([0.12, 0.01, 0.10, 0.25])
    got = closest_score_pairing(scores, [0, 1], [2, 3])
    assert [(a, b) for a, b, _ in got] == [(0, 3), (1, 2)]
    assert closest_score_pairing(scores, [1], [3]) == []


def run(project, data, output):
    synthetic_check()
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / x) for x in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    association = SimpleNamespace(**runpy.run_path(str(PREDECESSOR / "study.py")))
    reference = SimpleNamespace(**runpy.run_path(str(REFERENCE)))
    engine = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter" / "rd_filter.py"))).engine
    previous = load(PREDECESSOR / "lock.json")
    candidates = {day: engine.original(data, day, "full") for day in DAYS}
    candidate_digests = {day: sha256(np.asarray(rows, dtype="<f8").tobytes()).hexdigest()
                         for day, rows in candidates.items()}
    if candidate_digests != previous["candidate_digest"]:
        raise ValueError("Fixed candidate sequence changed")
    cuts = previous["fixed_cuts"]
    write(output / "lock.json", {
        "protocol_sha256": digest(HERE / "PROTOCOL_ZH.md"),
        "original_candidate_lock_sha256": digest(PREDECESSOR / "lock.json"),
        "candidate_digests": candidate_digests, "fixed_cuts": cuts,
        "annular_bands_m": BANDS, "association_radii_m": RADII, "maximum_pair_score_gap": MAX_SCORE_GAP,
        "reference_read_before_lock": False, "formal_confirmation_scored": False,
    })
    days = {}
    for day, rows in candidates.items():
        refs, grid = engine.references(project, data, day)
        positions = engine.sphere(rows, grid)
        scene, tree = engine.scene(rows, positions, refs)
        days[day] = day_summary(day, rows, scene, tree, grid, reference, data, association, cuts)
        report, _, _, _ = days[day]
        print(day, report["observed_search_cells"], report["known_ships_by_stage"],
              {key: x["pairs"] for key, x in report["score_matched_pairs"].items()}, flush=True)
    workpoints = budget(days, cuts)
    print({k: (row["fixed_high_charged_extras"], row["minimum_extras_for_71_ships"],
               row["max_ship_matches_at_1_extra"]) for k, row in workpoints.items()}, flush=True)
    write(output / "results.json", {
        "dates": {day: value[0] for day, value in days.items()},
        "fixed_rank_virtual_cost": workpoints,
        "known_ship_references": sum(sum(value[0]["known_ships_by_stage"].values()) for value in days.values()),
        "observed_search_area_km2": area_km2(sum(value[0]["observed_search_cells"] for value in days.values())),
        "unmatched_roles_adjudicated_as_nonship": False,
        "formal_confirmation_scored": False,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        with TemporaryDirectory(prefix="july_background_check_", dir=HERE) as temporary:
            replay = Path(temporary)
            run(args.project, args.data, replay)
            files = ("lock.json", "results.json")
            if any((replay / name).read_bytes() != (HERE / name).read_bytes() for name in files):
                raise ValueError("Independent replay disagrees with saved aggregates")
            write(HERE / "verification.json", {
                "byte_identical_independent_replay": True,
                "sha256": {name: digest(HERE / name) for name in files},
                "source_sha256": digest(Path(__file__)),
            })
    else:
        run(args.project, args.data, HERE)


if __name__ == "__main__":
    main()
