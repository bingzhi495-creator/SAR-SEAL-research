"""Keep the emitted alarms and spatial islands fixed while testing ship-association evidence."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "west_alarm_group_resolution"
sys.path.insert(0, str(PREVIOUS))
from audit_groups import Alarm, EDGE, EXTRAS, LATE, SCOPES, audit, frontier, group_counts, original, save, scene_for, two_dates

NOMINAL_M = 200.
GROUP_M = 400.
SENSITIVITY = (120., 160., 200.)


@dataclass
class Site:
    day: str
    position: np.ndarray
    references: tuple[tuple[int, str, float], ...]
    prior_role: str


def allowed(site, distance, unique):
    if unique and len(site.references) != 1:
        return ()
    return tuple(ref for ref, role, separation in site.references if role == "ship" and separation <= distance)


def capacity(group, radius, unique, charge_unclear):
    observations = []
    for site in group:
        eligible = allowed(site, radius, unique)
        contested = unique and len(site.references) > 1
        lost_ship_edge = bool(allowed(site, NOMINAL_M, False)) and not eligible
        role = "unresolved" if contested or lost_ship_edge else site.prior_role
        observations.append(Alarm(site.day, site.position, eligible, role))
    result = group_counts(observations)
    if charge_unclear:
        result["extra"] += result["roles"].get("unresolved", 0)
    return result


def components(alarms, shared_dates):
    xyz = np.array([p.position for p in alarms])
    edges = cKDTree(xyz).query_pairs(GROUP_M + 1e-6, output_type="ndarray")
    if not shared_dates:
        days = np.array([p.day for p in alarms])
        edges = edges[days[edges[:, 0]] == days[edges[:, 1]]]
    graph = csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(alarms), len(alarms)))
    n, index = connected_components(graph, directed=False)
    groups, owner = [[] for _ in range(n)], {}
    for row, part in zip(alarms, index, strict=True):
        groups[part].append(row)
        for ref in allowed(row, NOMINAL_M, False):
            key = (row.day, ref)
            assert owner.setdefault(key, part) == part
    return groups


def max_matching(group, radius, unique, no_refs=()):
    blocked = set(no_refs)
    keys, rows, refs = {}, [], []
    for i, site in enumerate(group):
        for ref in allowed(site, radius, unique):
            key = (site.day, ref)
            if key not in blocked:
                refs.append(keys.setdefault(key, len(keys)))
                rows.append(i)
    if not keys:
        return 0
    graph = csr_matrix((np.ones(len(rows)), (rows, refs)), shape=(len(group), len(keys)))
    return int((maximum_bipartite_matching(graph, perm_type="column") >= 0).sum())


def bottleneck(groups, target, unique):
    """Smallest geometric gate permitting target matches if extras can all be resolved."""
    grid = sorted({d for group in groups for site in group for _, role, d in site.references
                   if role == "ship" and (not unique or len(site.references) == 1)})
    if not grid or sum(max_matching(g, grid[-1], unique) for g in groups) < target:
        return None
    lo, hi = -1, len(grid) - 1
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if sum(max_matching(g, grid[mid], unique) for g in groups) >= target:
            hi = mid
        else:
            lo = mid
    return float(grid[hi])


def required_groups(gains, deficit):
    """Minimum groups to corroborate if every selected group gains its full nominal capacity."""
    if deficit == 0:
        return 0
    reached = 0
    for n, value in enumerate(sorted(gains, reverse=True), 1):
        reached += value
        if reached >= deficit:
            return n
    return None


def evaluate(groups, target, budget, nominal, radius, unique):
    cautious = [capacity(g, radius, unique, True) for g in groups]
    relaxed = [capacity(g, radius, unique, False) for g in groups]
    maximum = sum(x["ships"] for x in cautious)
    deficit = max(0, target - maximum)
    gains = [old["ships"] - new["ships"] for old, new in zip(nominal, cautious, strict=True)]
    assert all(k >= 0 for k in gains)
    losses = Counter()
    groups_with_losses = Counter()
    for old, gain in zip(nominal, gains, strict=True):
        if gain:
            kind = "mixed_at_nominal_gate" if old["extra"] else "no_extra_at_nominal_gate"
            losses[kind] += gain
            groups_with_losses[kind] += 1
    if unique:
        # A unique candidate has one admissible edge in the full nominal graph.
        # Fixing one such candidate per clean reference cannot impair extension.
        for group, row, old in zip(groups, cautious, nominal, strict=True):
            certified = {(s.day, ref) for s in group for ref in allowed(s, radius, True)}
            assert row["ships"] == len(certified)
            assert max_matching(group, NOMINAL_M, False, certified) + len(certified) == old["ships"]
    mixed = [g for g in cautious if g["ships"] and g["extra"]]
    unconfirmed_mixed = sum(g["roles"].get("unresolved", 0) for g in mixed)
    return dict(maximum_certified_ships=maximum, additional_certifications_needed=deficit,
                maximum_reference_bottleneck_feasible=target <= sum(g["ships"] for g in nominal),
                minimum_groups_to_restore_nominal_edges=required_groups(gains, deficit),
                groups_with_lost_ship_capacity=sum(k > 0 for k in gains),
                lost_ship_capacity_by_nominal_group_kind=dict(losses),
                groups_with_lost_capacity_by_nominal_group_kind=dict(groups_with_losses),
                capacity_if_only_corroborating_nominal_mixed_groups=maximum + losses["mixed_at_nominal_gate"],
                unresolved_candidates=sum(g["roles"].get("unresolved", 0) for g in cautious),
                unresolved_in_still_mixed_groups=unconfirmed_mixed,
                charge_unresolved=frontier([(g["ships"], g["extra"]) for g in cautious], target, budget),
                waive_unresolved=frontier([(g["ships"], g["extra"]) for g in relaxed], target, budget))


def cases_for_scope(data, project, scope, old):
    banks = {}
    for day in LATE:
        calls = original(data, day, scope)
        origin = audit.origin(data, day, original(data, day, "full"))
        truth = audit.references(project, data, day, origin)[scope]
        scene = scene_for(calls, truth, origin)
        banks[day] = calls, scene, two_dates(project, scene.positions)
    for case, previous in old.items():
        sites = []
        catalogue = case.startswith("catalogue")
        threshold = previous["threshold"]
        for day, (calls, scene, reject) in banks.items():
            keep = ~reject if catalogue else np.ones(len(calls), bool)
            marked = scene.mark(calls[keep])
            assert dict(Counter(role for z, role, _, _ in marked if z >= threshold)) == previous["raw"]["days"][day]
            loc = np.asarray([point for _, point in scene.events])
            indices = np.flatnonzero(keep & (calls[:, 0] >= threshold))
            near = cKDTree(loc).query_ball_point(scene.positions[indices], NOMINAL_M)
            for i, neighbors in zip(indices, near, strict=True):
                alternatives = tuple((int(j), scene.events[j][0], float(np.linalg.norm(loc[j] - scene.positions[i])))
                                     for j in neighbors)
                raw_ship, raw_role = scene.neighbors[i]
                assert set(raw_ship) == {j for j, role, _ in alternatives if role == "ship"}
                sites.append(Site(day, scene.positions[i], alternatives, raw_role))
        yield case, previous, sites


def run(data, project, output):
    old = audit.read(PREVIOUS / "results.json")["scopes"]
    result = {}
    for scope, (area, n) in SCOPES.items():
        target, budget = (4 * n + 4) // 5, int(area // 1000)
        cases = {}
        for name, previous, sites in cases_for_scope(data, project, scope, old[scope]["cases"]):
            variants = {}
            for shared in (False, True):
                label = "400m_shared_dates" if shared else "400m_separate_dates"
                groups = components(sites, shared)
                nominal = [capacity(g, NOMINAL_M, False, False) for g in groups]
                thresholds = {}
                for radius in SENSITIVITY:
                    for unique in (False, True):
                        key = f"{int(radius)}m_{'unique_nominal' if unique else 'any_ship'}"
                        thresholds[key] = evaluate(groups, target, budget, nominal, radius, unique)
                reference = previous["groups"][label]
                assert len(groups) == reference["groups"]
                nominal_out = thresholds["200m_any_ship"]
                assert nominal_out["maximum_certified_ships"] == reference["maximum_reference_matching"]
                assert all(nominal_out["charge_unresolved"][x] == reference[x]
                           for x in nominal_out["charge_unresolved"])
                variants[label] = dict(groups=len(groups), tests=thresholds,
                                       tightest_gate_any_ship_m=bottleneck(groups, target, False),
                                       tightest_gate_unique_nominal_m=bottleneck(groups, target, True))
            categories = Counter()
            for site in sites:
                ship = allowed(site, NOMINAL_M, False)
                if ship:
                    if len(site.references) == 1:
                        categories["unique_ship_within_120m" if allowed(site, 120., True)
                                   else "unique_ship_120_to_200m"] += 1
                    else:
                        categories["multiple_nominal_references_with_ship"] += 1
                else:
                    categories["no_nominal_ship"] += 1
            cases[name] = dict(threshold=previous["threshold"], alarm_count=len(sites), nominal_slot_types=dict(categories),
                               regimes=variants)
        result[scope] = dict(reference_ships=n, area_km2=area, target=target, extra_budget=budget, cases=cases)
    save(output, dict(diagnostic_only=True, unchanged_400m_geometry=True, unchanged_original_alarm_universe=True,
                      unresolved_rows_never_counted_as_vessels=True, formal_confirmation_scored=False, scopes=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    run(args.data, args.project, args.output)
