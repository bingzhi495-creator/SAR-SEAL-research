"""Quantify the false-alarm edits needed after ordinary development coverage is complete."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "rd_false_collision_audit"))
from collision import LATER, associate, load

CATEGORIES = ("explicit_nonship", "unmatched", "duplicate")
RADII = (250, 400, 800)
MODES = ("ordinary", "three_stage", "three_stage_wrong", "three_stage_scalar")
TARGET = "first_group_at_recall80"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def workload(breakdown, ships, area, budget):
    need = (4 * ships + 4) // 5
    hit = breakdown.get("tp", 0)
    extra = {k: breakdown.get(k, 0) for k in CATEGORIES}
    total = sum(extra.values())
    best_after = {}
    for excluded in CATEGORIES:
        remaining = total - extra[excluded]
        best_after[excluded] = dict(
            remaining_count=remaining,
            precision=hit / (hit + remaining) if hit + remaining else None,
            extras_per_thousand=1000 * remaining / area,
        )
    return dict(ships=ships, measured_area_km2=area, required_hits=need, pooled_extra_budget=budget,
                hit=hit, extra=extra, extra_total=total, ignored=breakdown.get("ignored", 0),
                hits_that_can_be_lost_at_same_prefix=max(0, hit - need), shortfall_hits=max(0, need-hit),
                minimum_extra_removals_if_hits_retained=max(0, total-budget),
                minimum_removals_by_type_even_if_other_types_fully_removed={
                    k: max(0, count-budget) for k, count in extra.items()},
                perfect_veto_for_only_one_type=best_after)


def bins(distances):
    edges = (200, *RADII)
    assert np.all(distances > edges[0])
    counts = {f"in_{left}_to_{right}_metres": int(np.count_nonzero(
        (distances > left) & (distances <= right))) for left, right in zip(edges[:-1], edges[1:])}
    counts[f"beyond_{edges[-1]}_metres"] = int(np.count_nonzero(distances > edges[-1]))
    assert sum(counts.values()) == len(distances)
    return counts


def extra_match(alarms, available_ships, radius):
    if not len(alarms) or not len(available_ships):
        return 0, 0
    nearby = cKDTree(available_ships).query_ball_point(alarms, radius)
    row, col = [], []
    for i, matches in enumerate(nearby):
        row.extend([i] * len(matches))
        col.extend(matches)
    links = csr_matrix((np.ones(len(row), dtype=np.int8), (row, col)),
                       shape=(len(alarms), len(available_ships)))
    best = maximum_bipartite_matching(links, perm_type="column")
    n = int(np.count_nonzero(best >= 0))
    direct = np.linalg.norm(alarms[:,None,:] - available_ships[None,:,:], axis=2) <= radius
    assert np.array_equal(links.toarray().astype(bool), direct)
    u, v = linear_sum_assignment(-direct.astype(np.int8))
    assert n == int(np.count_nonzero(direct[u, v])) <= min(len(alarms), len(available_ships))
    return sum(bool(x) for x in nearby), n


def proximity(values, xyz, references, tags, ids, threshold):
    selected = values >= threshold
    tagged = Counter(tags[selected])
    locations = np.stack([p for _, p in references])
    roles = np.array([k for k,_ in references])
    active_vessel_ids = ids[selected & (tags == "tp")]
    assert len(set(active_vessel_ids)) == tagged["tp"]
    missed = (roles == "ship") & ~np.isin(np.arange(len(references)), active_vessel_ids)
    warnings = xyz[selected & (tags == "unmatched")]
    closest, nearest = cKDTree(locations).query(warnings)
    direct = np.linalg.norm(warnings[:,None,:] - locations[None,:,:], axis=2)
    np.testing.assert_allclose(closest, direct.min(axis=1), rtol=0, atol=1e-9)
    np.testing.assert_allclose(closest, direct[np.arange(len(warnings)), nearest], rtol=0, atol=1e-9)
    report = dict(breakdown=tagged, threshold=float(threshold), missing_ship_references=int(missed.sum()),
                  unmatched_to_any_label_distance_bins=bins(closest),
                  nearest_role=Counter(roles[nearest]), wider_linkage_sensitivity={})
    for radius in RADII:
        near, maximum = extra_match(warnings, locations[missed], radius)
        report["wider_linkage_sensitivity"][str(radius)] = dict(
            alarms_near_an_unassigned_ship=near,
            maximum_new_pairs_if_every_permissive_match_were_correct=maximum,
            unmatched_remaining_even_at_this_bound=len(warnings) - maximum)
    return report


def run(data):
    src = PUBLIC / "west_complete_rd_fallback"
    p = read(src / "pooled.json")
    common = read(src / "common_cutoff.json")
    field = p["full_supported"]
    ships, area = field["ships"], field["area_km2"]
    budget = math.floor(area/1000)
    assert (ships, budget) == (165, 3)
    by_model = {}
    for mode in MODES:
        locked = common["results"]["full_supported"][mode]
        equal = field["models"][mode]["ranking"][TARGET]
        a = workload(locked["breakdown"], ships, area, budget)
        b = workload(equal["breakdown"], ships, area, budget)
        assert a["hit"] == locked["tp"] and a["extra_total"] == locked["fp"]
        assert b["hit"] == equal["tp"] and b["extra_total"] == equal["fp"]
        diff = {kind: a["extra"][kind] - b["extra"][kind] for kind in CATEGORIES}
        assert all(v >= 0 for v in diff.values())
        by_model[mode] = dict(
            frozen=a, same_132=b,
            admissions_from_same_132_to_original_locked_threshold={
                "new_hits": a["hit"] - b["hit"], **diff},
            frozen_by_day={day: common["by_day"][day]["full_supported"][mode]["breakdown"]
                           for day in LATER})
    ordinary = {}
    pooled = {name: Counter() for name in ("frozen", "same_132")}
    frozen = common["old_cutoff"]
    same = field["models"]["ordinary"]["ranking"][TARGET]["threshold"]
    for day in LATER:
        scores, alarms, references, _, covered = load(data, day)
        tags, ids, _, _ = associate(scores, alarms, references)
        pos = np.stack([p for _,p,_ in alarms])
        scenarios = dict(frozen=proximity(scores,pos,references,tags,ids,frozen),
                         same_132=proximity(scores,pos,references,tags,ids,same))
        ordinary[day] = dict(measured_area_km2=covered, by_point=scenarios)
        assert scenarios["frozen"]["breakdown"] == common["by_day"][day]["full_supported"]["ordinary"]["breakdown"]
        for mode, block in scenarios.items():
            pooled[mode].update(block["breakdown"])
    for mode, agg in pooled.items():
        assert agg["tp"] == by_model["ordinary"][mode]["hit"]
        assert all(agg[k] == by_model["ordinary"][mode]["extra"][k] for k in CATEGORIES)
    result = dict(formal_confirmation_scored=False,
        correction_burdens_by_model=by_model,
        ordinary_spatial_diagnostics_by_day=ordinary,
        orthogonal_rematches_are_geometric_upper_bounds_only=True,
        scene_distance_independently_recomputed=True,
        permissive_match_counts_independently_recomputed=True,
        compound_intermediates_used=False)
    (HERE/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    for mode, w in by_model.items():
        print(mode, "locked/same", w["frozen"]["extra"], w["same_132"]["extra"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    run(parser.parse_args().data)

