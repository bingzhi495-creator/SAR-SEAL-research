"""Fixed-threshold capacity of whole spatial alarm groups and selective splits."""
import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
EDGE = HERE.parent / "west_grd_tile_recovery"
sys.path.insert(0, str(EDGE))
from study_edge import LATE, SCOPES, audit, original, save, scene_for, two_dates

RADII_M = (400, 800, 1600)
EXTRAS = ("explicit_nonship", "unmatched", "duplicate")
INF = 10 ** 8


@dataclass
class Alarm:
    day: str
    position: np.ndarray
    neighbors: tuple
    role_without_ship: str


def group_counts(alarms):
    known, links, rows = {}, [], []
    roles = Counter()
    for i, alarm in enumerate(alarms):
        if alarm.neighbors:
            for ref in alarm.neighbors:
                key = alarm.day, ref
                links.append(known.setdefault(key, len(known)))
                rows.append(i)
        else:
            roles[alarm.role_without_ship] += 1
    if known:
        graph = csr_matrix((np.ones(len(rows)), (rows, links)), shape=(len(alarms), len(known)))
        ships = int((maximum_bipartite_matching(graph, perm_type="column") >= 0).sum())
    else:
        ships = 0
    roles["duplicate"] = len(alarms) - sum(roles.values()) - ships
    return dict(ships=ships, extra=sum(roles[k] for k in EXTRAS), roles=dict(roles),
                size=len(alarms), number_of_days=len({alarm.day for alarm in alarms}))


def build_groups(alarms, radius, shared_dates):
    if radius < 400:
        raise ValueError("400 m is required to keep all matches to each 200 m reference in one group")
    if not alarms:
        return []
    xy = np.array([alarm.position for alarm in alarms])
    edges = cKDTree(xy).query_pairs(radius + 1e-6, output_type="ndarray")
    if not shared_dates:
        day = np.asarray([alarm.day for alarm in alarms])
        edges = edges[day[edges[:, 0]] == day[edges[:, 1]]]
    adjacency = csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(xy), len(xy)))
    count, index = connected_components(adjacency, directed=False)
    groups, owner = [[] for _ in range(count)], {}
    for alarm, component in zip(alarms, index, strict=True):
        groups[component].append(alarm)
        for ref in alarm.neighbors:
            assert owner.setdefault((alarm.day, ref), component) == component
    return [group_counts(group) for group in groups]


def frontier(groups, target, budget):
    total_ships = sum(n for n, _ in groups)
    kept = np.full(total_ships + 1, INF, dtype=int)
    kept[0] = 0
    marked = np.full((target + 1, budget + 1), INF, dtype=int)
    marked[0, 0] = 0
    for ships, extra in groups:
        if not ships:
            continue
        allowed = kept.copy()
        allowed[ships:] = np.minimum(allowed[ships:], kept[:-ships] + extra)
        kept = allowed
        after_group = marked.copy()
        for n in np.flatnonzero(np.any(marked < INF, axis=1)):
            add = min(target, n + ships)
            if extra <= budget:
                after_group[add, extra:] = np.minimum(after_group[add, extra:], marked[n, :budget + 1 - extra])
            if extra:
                after_group[add] = np.minimum(after_group[add], marked[n] + 1)
        marked = after_group
    best = int(kept[target:].min()) if target <= total_ships else INF
    repair = np.minimum.accumulate(marked[target])
    return dict(max_ships_whole_groups_by_extra=[int(np.flatnonzero(kept <= k)[-1]) for k in range(budget + 1)],
                min_extra_whole_groups_at_target=best if best < INF else None,
                min_mixed_groups_to_split_by_extra=[int(v) if v < INF else None for v in repair])


def describe(groups, target, budget):
    mixes = [g for g in groups if g["ships"] and g["extra"]]
    pure_extra = [g for g in groups if not g["ships"] and g["extra"]]
    mixed_roles = Counter()
    for group in mixes:
        mixed_roles.update(group["roles"])
    role_resolution = {}
    for name, remaining in (("resolve_known_nonship_and_duplicate", ("unmatched",)),
                            ("resolve_unmatched", ("explicit_nonship", "duplicate"))):
        adjusted = [(g["ships"], sum(g["roles"].get(role, 0) for role in remaining)) for g in groups]
        role_resolution[name] = frontier(adjusted, target, budget)
    return dict(groups=len(groups), spatially_repeated_groups=sum(g["number_of_days"] > 1 for g in groups),
                pure_extra_groups=len(pure_extra), pure_extra_alarms=sum(g["extra"] for g in pure_extra),
                mixed_groups=len(mixes), ships_in_mixed_groups=sum(g["ships"] for g in mixes),
                mixed_group_alarms=sum(g["extra"] for g in mixes), roles_in_mixed_groups=dict(mixed_roles),
                max_group_size=max((g["size"] for g in groups), default=0),
                maximum_reference_matching=sum(g["ships"] for g in groups),
                ideal_role_resolution=role_resolution,
                **frontier([(g["ships"], g["extra"]) for g in groups], target, budget))


def fixed_alarms(banks, threshold, catalog):
    alarms, actual = [], {}
    for day, (calls, graph, known) in banks.items():
        keep = ~known if catalog else np.ones(len(calls), bool)
        marks = graph.mark(calls[keep])
        actual[day] = dict(Counter(role for z, role, _, _ in marks if z >= threshold))
        for i in np.flatnonzero(keep & (calls[:, 0] >= threshold)):
            refs, alternative = graph.neighbors[i]
            alarms.append(Alarm(day, graph.positions[i], tuple(refs), alternative))
    return alarms, actual


def run(data, project, output):
    published = audit.read(EDGE / "results.json")
    summaries = {}
    for scope, (area, quota) in SCOPES.items():
        banks = {}
        for day in LATE:
            calls = original(data, day, scope)
            origin = audit.origin(data, day, original(data, day, "full"))
            refs = audit.references(project, data, day, origin)[scope]
            s = scene_for(calls, refs, origin)
            banks[day] = calls, s, two_dates(project, s.positions)
        assert sum(len(s.ship_ids) for _, s, _ in banks.values()) == quota
        target, budget = (4 * quota + 4) // 5, int(area // 1000)
        cases = {}
        for detector in ("original", "catalogue"):
            known = published["scopes"][scope]["methods"][detector]
            for name, preset in (("july_recall80_lock", known["locked"]["cal_recall80"]),
                                 ("late_same_recall80", known["retrospective"]["cal_recall80"])):
                alarms, actual = fixed_alarms(banks, preset["threshold"], detector == "catalogue")
                assert actual == preset["days"]
                regimes = {}
                for r in RADII_M:
                    for cross in (False, True):
                        key = f"{r}m_{'shared_dates' if cross else 'separate_dates'}"
                        regimes[key] = describe(build_groups(alarms, r, cross), target, budget)
                cases[f"{detector}_{name}"] = dict(threshold=preset["threshold"], raw=preset, groups=regimes)
        summaries[scope] = dict(area_km2=area, reference_ships=quota, target=target, extra_budget=budget, cases=cases)
    save(output, dict(fixed_operating_point_recall_targets=True, uses_late_truth_for_capacity_only=True,
                      whole_group_veto_or_retain=True, split_assumes_perfect_selection_within_chosen_groups=True,
                      diagnostics_change_no_formal_score=True, formal_confirmation_scored=False, scopes=summaries))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    p.add_argument("--output", type=Path, default=HERE / "results.json")
    args = p.parse_args()
    run(args.data, args.project, args.output)
