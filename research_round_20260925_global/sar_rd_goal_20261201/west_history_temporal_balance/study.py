"""Compare site geometry and temporal span at balanced ordinary history budgets."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
EARLY = ("20200719", "20200724")
LATE = ("20200824", "20200910")
SCOPES = {"july": (EARLY, "full", 88, 1),
          "late_full": (LATE, "full", 165, 3),
          "late_external": (LATE, "sub", 32, 0)}
GEOGRAPHIC_CELL = 10000.
HISTORY_RADIUS = 200.
TRUE_ORDER = tuple(range(5))
ORDERS = tuple(permutations(TRUE_ORDER))


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")


def digest_masks(*masks):
    return sha256(np.packbits(np.asarray(masks), axis=-1).tobytes()).hexdigest()


def dated_votes(history, positions, days):
    tree, roles, dates = history
    groups = tree.query_ball_point(positions, HISTORY_RADIUS)
    day_codes = dict(zip(days, (1 << i for i in range(len(days))), strict=True))
    vote_mask = np.zeros(len(positions), dtype=int)
    nearby_mask = np.zeros(len(positions), dtype=int)
    nearby_nonships = np.zeros(len(positions), dtype=int)
    nearest = np.full(len(positions), np.inf)
    for i, neighbors in enumerate(groups):
        for day in set(dates[neighbors]):
            nearby_mask[i] |= day_codes[day]
        for day in set(dates[neighbors][roles[neighbors] == "nonship"]):
            nearby_nonships[i] |= day_codes[day]
        if not neighbors or np.any(roles[neighbors] != "nonship"):
            continue
        vote_mask[i] = nearby_mask[i]
        nearest[i] = np.linalg.norm(tree.data[neighbors] - positions[i], axis=1).min()
    counts = np.array([int(bit).bit_count() for bit in vote_mask])
    return vote_mask, counts, nearest, nearby_mask, nearby_nonships


def span_table(days):
    dates = np.array([f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in days], dtype="datetime64[D]").astype(int)
    table = np.zeros((len(ORDERS), 1 << len(days)), dtype=int)
    for row, order in enumerate(ORDERS):
        lookup = dates[list(order)]
        for key in range(1, table.shape[1]):
            selected = [lookup[i] for i in range(len(days)) if key & (1 << i)]
            table[row, key] = max(selected) - min(selected)
    return table


def propose(calls, origin, positions, history, days, tables, cuts):
    bits, counts, nearest, nearby, nearby_nonships = dated_votes(history, positions, days)
    eligible = counts >= 2
    cells = np.floor((origin + 20. * np.column_stack((calls[:, 2] + .5, -calls[:, 1] - .5)))
                     / GEOGRAPHIC_CELL).astype(int)
    score = calls[:, 0]
    score_bin = np.searchsorted((cuts["high"], cuts["strict"]), score, side="right")
    strata = defaultdict(list)
    for i in np.flatnonzero(eligible):
        strata[(*cells[i], score_bin[i], counts[i])].append(i)
    geographic = np.zeros(len(calls), dtype=bool)
    temporal = np.zeros((len(ORDERS), len(calls)), dtype=bool)
    for ids_list in strata.values():
        quota = len(ids_list) // 2
        if quota == 0:
            continue
        ids = np.asarray(ids_list, dtype=int)
        base_order = np.lexsort((ids, -score[ids], nearest[ids]))
        by_geo = ids[base_order]
        geographic[by_geo[:quota]] = True
        # A stable temporal sort preserves the geographic and original-score tie break.
        longest = np.argsort(-tables[:, bits[by_geo]], axis=1, kind="stable")[:, :quota]
        np.put_along_axis(temporal, by_geo[longest], True, axis=1)
    if np.any(temporal.sum(axis=1) != geographic.sum()):
        raise ValueError("Date permutations changed the quota")
    high = score_bin > 0
    if np.any(temporal[:, high].sum(axis=1) != geographic[high].sum()):
        raise ValueError("A date permutation changed the fixed-high number of removals")
    temporal_mask = temporal[0]
    difference = temporal_mask ^ geographic
    varying = np.any(temporal != geographic, axis=0)
    eligible_day_signatures = Counter(bits[eligible])
    return geographic, temporal, eligible, {
        "total_candidates": len(calls),
        "total_candidate_eligible": int(eligible.sum()),
        "fixed_high_total_candidates": int(high.sum()),
        "fixed_high_eligible": int((eligible & high).sum()),
        "fixed_high_with_any_historical_reference_nearby": int((high & (nearby > 0)).sum()),
        "fixed_high_nearby_history_by_source_day": {
            day: {
                "any_role": int((high & ((nearby & (1 << i)) != 0)).sum()),
                "explicit_nonship": int((high & ((nearby_nonships & (1 << i)) != 0)).sum()),
            }
            for i, day in enumerate(days)
        },
        "all_score_eligible_date_signatures": {
            "+".join(day for i, day in enumerate(days) if key & (1 << i)): total
            for key, total in eligible_day_signatures.items()
        },
        "strata": len(strata),
        "strata_with_at_least_two_candidates": sum(len(ids) >= 2 for ids in strata.values()),
        "actual_dates_and_geometry_common_removals": int((geographic & temporal_mask).sum()),
        "actual_dates_and_geometry_common_removals_at_high": int((geographic & temporal_mask & high).sum()),
        "actual_dates_and_geometry_swapped_pairs": int(difference.sum()) // 2,
        "actual_dates_and_geometry_swapped_pairs_at_high": int((difference & high).sum()) // 2,
        "maximum_swapped_pairs_over_all_permutations_at_high": int(
            np.count_nonzero(temporal[:, high] ^ geographic[high], axis=1).max()) // 2,
        "unique_masks_over_all_permutations_at_high": len(
            {packed.tobytes() for packed in np.packbits(temporal[:, high], axis=1)}),
        "selected": int(geographic.sum()),
        "selected_at_high": int((geographic & high).sum()),
        "candidates_affected_by_a_source_date_permutation": int(varying.sum()),
        "candidate_date_vote_histogram_at_high": {int(k): v for k, v in Counter(counts[eligible & high]).items()},
        "source_time_span_days_histogram_at_high": {
            int(k): v for k, v in Counter(tables[0, bits[eligible & high]]).items()
        },
    }


def compact_distribution(measures):
    result = {}
    for cut, arms in measures.items():
        result[cut] = {}
        for name, values in arms.items():
            histogram = Counter(values)
            true = values[0]
            result[cut][name] = {"actual_date_score": true,
                                 "date_permutation_histogram": {str(k): v for k, v in histogram.items()},
                                 "number_strictly_less": sum(v < true for v in values),
                                 "number_strictly_greater": sum(v > true for v in values)}
    return result


def score_scope(scenes, frames, cuts, snapshots, capacity, ships, cap):
    masks = {"original": {}, "historical_without_quota": {}, "geometry_balanced": {}, "span_balanced": {}}
    for day, frame in frames.items():
        _, geo, permutations_used, eligible, _ = frame
        masks["original"][day] = np.zeros(len(geo), dtype=bool)
        masks["historical_without_quota"][day] = eligible
        masks["geometry_balanced"][day] = geo
        masks["span_balanced"][day] = permutations_used[0]
    summary = {}
    for name, chosen in masks.items():
        scored = {day: scene.mark(frames[day][0][~chosen[day]]) for day, scene in scenes.items()}
        summary[name] = {"fixed_cuts": snapshots(scored, cuts),
                         "original_rank_prefix_after_veto": capacity(scored, ships, cap)}
    measurements = {}
    scopes_high = {day: frame[0][:, 0] >= cuts["high"] for day, frame in frames.items()}
    for draw in range(len(ORDERS)):
        scores = {day: scene.mark(frames[day][0][scopes_high[day] & ~frames[day][2][draw]])
                  for day, scene in scenes.items()}
        for cut, outcome in snapshots(scores, cuts).items():
            report = measurements.setdefault(cut, defaultdict(list))
            for role in ("tp", "explicit_nonship", "unmatched", "duplicate"):
                report[role].append(outcome["roles"][role])
            report["charged_extras"].append(outcome["charged_extras"])
    return {
        "ship_references": ships, "charged_budget": cap, "methods": summary,
        "source_date_permutations": compact_distribution(measurements),
        "pre_reference_coverage": {d: frame[-1] for d, frame in frames.items()},
    }


def self_check():
    from scipy.spatial import cKDTree

    days = ("20200407", "20200421", "20200511", "20200514", "20200630")
    t = span_table(days)
    assert t[0, 1 | 16] == 84
    assert sorted(set(t[:, 1 | 16])) == [3, 14, 20, 23, 34, 37, 47, 50, 70, 84]
    site_rows = np.array([[100., 0., 0.], [100., 20., 0.], [130., 100., 0.]])
    points = np.array([[100., 0., 0.], [100., 20., 0.], [700., 0., 0.]])
    hist = (cKDTree(site_rows), np.array(["nonship", "nonship", "ship"]), np.array([days[0], days[1], days[2]]))
    masks, votes, _, nearby, _ = dated_votes(hist, points, days)
    assert masks.tolist() == [0, 0, 0] and votes.sum() == 0
    assert nearby.tolist() == [7, 7, 0]
    assert len(ORDERS) == len(set(ORDERS)) == 120 and ORDERS[0] == TRUE_ORDER


def run(project, data, output):
    self_check()
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    reference = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_seed_consensus/early_reference.py")))
    historical = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_facility_conditional/history.py")))
    helper = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_nonship_geographic_veto/study.py")))
    engine = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py"))).engine
    original_lock = load(PUBLIC / "west_annotation_priority/lock.json")
    cuts = load(PUBLIC / "west_july_association_radius/lock.json")["fixed_cuts"]
    historical_dates = historical.HISTORY
    tables = span_table(historical_dates)
    cat = historical.catalogue(project)
    already_recovered = {}
    frames, receipts = {}, {}
    for region, (days, scope, _, _) in SCOPES.items():
        frames[region], receipts[region] = {}, {}
        for day in days:
            calls = engine.original(data, day, scope)
            sequence = sha256(np.asarray(calls, dtype="<f8").tobytes()).hexdigest()
            if sequence != original_lock["candidate_sha256"][f"{day}/{scope}"]:
                raise ValueError("Ordinary original candidates do not match predecessor")
            if day in EARLY:
                product = reference.read(project / reference.SCENE_FILES[day])["product"]
                grid = reference.recover_grid(project, data, day, product)
                origin = grid.origin
                positions = grid(calls[:, 1], calls[:, 2])
                already_recovered[day] = grid
            else:
                if day not in already_recovered:
                    already_recovered[day] = engine.audit.origin(data, day, engine.original(data, day, "full"))
                origin = already_recovered[day]
                positions = engine.audit.inverse_utm(engine.audit.points(calls, origin))
            geo, perm, eligible, receipt = propose(calls, origin, positions, cat, historical_dates, tables, cuts)
            if not np.array_equal(eligible, historical.veto(cat, positions)):
                raise ValueError("Existing geographic veto membership changed")
            frames[region][day] = calls, geo, perm, eligible, receipt
            receipts[region][day] = {
                "candidate_sha256": sequence, "all_date_permutations_sha256": digest_masks(*perm),
                "pure_geography_sha256": digest_masks(geo), "published_history_membership_sha256": digest_masks(eligible),
            }
            print(region, day, receipt, flush=True)
    write(output / "lock.json", {
        "protocol_sha256": digest(HERE / "PROTOCOL_ZH.md"),
        "score_cuts": cuts, "source_dates": historical_dates, "source_date_permutations": len(ORDERS),
        "frozen_location_and_time_masks": receipts, "current_evaluation_roles_seen_before_lock": False,
        "formal_confirmation_scored": False,
    })
    results = {}
    for region, (days, scope, ships, cap) in SCOPES.items():
        scenes = {}
        for day in days:
            calls = frames[region][day][0]
            origin = already_recovered[day]
            if day in EARLY:
                truth, grid = reference.references(project, data, day, origin)
                scenes[day] = engine.scene(calls, engine.sphere(calls, grid), truth)[0]
            else:
                truth = engine.audit.references(project, data, day, origin)[scope]
                scenes[day] = engine.scene_for(calls, truth, origin)
        if sum(len(scene.ship_ids) for scene in scenes.values()) != ships:
            raise ValueError("Reference denominator changed")
        results[region] = score_scope(scenes, frames[region], cuts, helper.snapshot, helper.read_curve, ships, cap)
        print(region, {method: (value["fixed_cuts"]["high"]["roles"]["tp"], value["fixed_cuts"]["high"]["charged_extras"])
                       for method, value in results[region]["methods"].items()}, flush=True)
    prior = results["late_full"]["methods"]
    for name, (tp, extra) in {"original": (136, 631), "historical_without_quota": (135, 479)}.items():
        actual = prior[name]["fixed_cuts"]["high"]
        if (actual["roles"]["tp"], actual["charged_extras"]) != (tp, extra):
            raise ValueError("Published high operating point did not replay")
    write(output / "results.json", {
        "scopes": results, "formal_confirmation_scored": False,
        "source_reference_roles_by_day": {
            day: dict(Counter(cat[1][cat[2] == day])) for day in historical_dates
        },
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        with TemporaryDirectory(prefix="history_time_verify_", dir=HERE) as folder:
            replay = Path(folder)
            run(args.project, args.data, replay)
            names = ("lock.json", "results.json")
            if any((replay / name).read_bytes() != (HERE / name).read_bytes() for name in names):
                raise ValueError("Independent workpoint replay disagrees")
        write(HERE / "verification.json", {
            "byte_identical_independent_replay": True, "synthetic_controls_passed": True,
            "sha256": {name: digest(HERE / name) for name in (*names, "study.py")},
        })
    else:
        run(args.project, args.data, HERE)


if __name__ == "__main__":
    main()
