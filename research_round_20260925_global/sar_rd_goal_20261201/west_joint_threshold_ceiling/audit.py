"""Retrospective upper bound for fixed RD candidates and a second, focused score."""
import argparse
from collections import Counter
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
DAYS = ('20200824', '20200910')
ARMS = ('labelled', 'permuted')
SHIP, EXPLICIT, UNKNOWN, IGNORE = range(4)


@dataclass
class Scene:
    day: str
    rd: np.ndarray
    focused: dict
    complete: np.ndarray
    kind: np.ndarray
    neighbors: tuple
    ships: int
    area: float
    coords: np.ndarray
    refs: list
    affine: object
    inverse: object


def load(root, source):
    sys.path.insert(0, str(source / 'focused_identity_full_sea'))
    import assessment as former

    former.scan.geolibs()
    scopes = {'full': [], 'external': []}
    for day in DAYS:
        refs_by_scope, affine, inverse = former.reference_sets(day, root)
        for scope, scenes in scopes.items():
            refs, area = refs_by_scope[scope + '_supported']
            with np.load(root / 'focused_identity_full_sea' / f'{day}_vh_{scope}.npz') as bank:
                rd, coords, complete = (bank[name] for name in ('baseline', 'coords', 'complete'))
                focused = {arm: bank[arm + '_only'] for arm in ARMS}
            assert np.isfinite(rd).all() and all(np.isfinite(v[complete]).all() for v in focused.values())
            assert complete.dtype == np.bool_ and np.all(np.diff(rd) <= 0)
            lon, lat = np.deg2rad(inverse.transform(*(affine * (coords[:, 1] + .5, coords[:, 0] + .5))))
            xyz = 6371008.8 * np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
            ref_xyz = np.array([p for _, p in refs])
            roles = np.array([k for k, _ in refs])
            ship_index = {i: j for j, i in enumerate(np.flatnonzero(roles == 'ship'))}
            neighbors, kinds = [], []
            for ids in cKDTree(ref_xyz).query_ball_point(xyz, 200):
                ships = tuple(ship_index[i] for i in ids if i in ship_index)
                neighbors.append(ships)
                kinds.append(SHIP if ships else IGNORE if np.any(roles[ids] == 'uncertain')
                             else EXPLICIT if ids else UNKNOWN)
            scenes.append(Scene(day, rd, focused, complete, np.asarray(kinds), tuple(neighbors),
                                len(ship_index), area, coords, refs, affine, inverse))
    return scopes, former


def matching(neighbors, ships):
    if not neighbors:
        return 0
    if all(len(refs) == 1 for refs in neighbors):
        return len({refs[0] for refs in neighbors})
    rows = [i for i, refs in enumerate(neighbors) for _ in refs]
    cols = [j for refs in neighbors for j in refs]
    graph = csr_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(len(neighbors), ships))
    return int(np.sum(maximum_bipartite_matching(graph) >= 0))


class Frontier:
    def __init__(self, rd, focus, kind, neighbors, ships):
        self.ships = ships
        positives = (kind == SHIP) & (focus > -np.inf)
        negatives = np.isin(kind, (EXPLICIT, UNKNOWN)) & (focus > -np.inf)
        self.pos_rd = rd[positives]
        self.pos_focus = focus[positives]
        self.neighbors = tuple(neighbors[i] for i in np.flatnonzero(positives))
        self.rd_edges = np.unique(self.pos_rd)[::-1]
        order = np.argsort(-rd[negatives], kind='stable')
        self.neg_rd = rd[negatives][order]
        self.neg_focus = focus[negatives][order]
        self.neg_prefix = np.searchsorted(-self.neg_rd, -self.rd_edges, side='right')

    def at(self, budget):
        """RD >= first edge and focused > second edge. Keep complete score ties."""
        best = 0
        witness = None
        for rd_edge, end in zip(self.rd_edges, self.neg_prefix):
            if end <= budget:
                focus_edge = -np.inf
            else:
                index = end - budget - 1
                focus_edge = np.partition(self.neg_focus[:end], index)[index]
            if focus_edge == np.inf:
                continue
            selected = np.flatnonzero((self.pos_rd >= rd_edge) & (self.pos_focus > focus_edge))
            if len(selected) <= best:
                continue
            reached = matching(tuple(self.neighbors[i] for i in selected), self.ships)
            if reached > best:
                best, witness = reached, (rd_edge, focus_edge)
        return best, witness

    def minimum_for(self, target):
        high = len(self.neg_rd)
        if self.at(high)[0] < target:
            return None
        low = -1
        while high - low > 1:
            mid = (low + high) // 2
            if self.at(mid)[0] >= target:
                high = mid
            else:
                low = mid
        return high


def build(scenes, arm, missing):
    neighbors = []
    n = 0
    focus = []
    for scene in scenes:
        neighbors.extend(tuple(n + i for i in refs) for refs in scene.neighbors)
        n += scene.ships
        focus.append(focus_values(scene, arm, missing))
    return Frontier(np.concatenate([s.rd for s in scenes]), np.concatenate(focus),
                    np.concatenate([s.kind for s in scenes]), tuple(neighbors), n)


def focus_values(scene, arm, missing):
    if arm == 'rd_only':
        return np.zeros_like(scene.rd)
    return np.where(scene.complete, scene.focused[arm], np.inf if missing == 'neutral' else -np.inf)


def dominance_costs(scenes, arm, policy):
    """Count all definite extras a nondecreasing rule must accept with each point."""
    rd = np.concatenate([s.rd for s in scenes])
    kind = np.concatenate([s.kind for s in scenes])
    complete = np.concatenate([s.complete for s in scenes])
    focus = np.where(complete, np.concatenate([s.focused[arm] for s in scenes]), 0.)
    neighbors = []
    ships = 0
    for scene in scenes:
        neighbors.extend(tuple(ships + i for i in refs) for refs in scene.neighbors)
        ships += scene.ships
    strata = (complete,) if policy == 'reject' else (complete, ~complete)
    costs, positives = [], []
    for stratum in strata:
        definite = np.isin(kind, (EXPLICIT, UNKNOWN)) & stratum
        nr, nf = rd[definite], focus[definite]
        for i in np.flatnonzero((kind == SHIP) & stratum):
            costs.append(np.count_nonzero((nr >= rd[i]) & (nf >= focus[i])))
            positives.append(neighbors[i])
    return np.asarray(costs, dtype=int), tuple(positives), ships


def dominance_at(table, budget):
    cost, neighbors, ships = table
    return matching(tuple(neighbors[i] for i in np.flatnonzero(cost <= budget)), ships)


def dominance_minimum_for(table, target):
    choices = np.unique(table[0])
    if not len(choices) or dominance_at(table, choices[-1]) < target:
        return None
    low, high = -1, len(choices) - 1
    while high - low > 1:
        middle = (high + low) // 2
        if dominance_at(table, choices[middle]) >= target:
            high = middle
        else:
            low = middle
    return int(choices[high])


def dominance_report(scenes, budget, target):
    result = {}
    for arm in ARMS:
        for policy in ('reject', 'separate_rd_fallback'):
            whole = dominance_costs(scenes, arm, policy)
            local = [dominance_costs([scene], arm, policy) for scene in scenes]
            per_day = [[dominance_at(table, k) for k in range(budget + 1)] for table in local]
            result[f'{arm}_{policy}'] = dict(
                max_reachable_ship_upper_bound_by_extra_limit=[dominance_at(whole, k) for k in range(budget + 1)],
                minimum_extra_lower_bound_at_recall80=dominance_minimum_for(whole, target),
                ship_upper_bound_with_separate_date_rules_at_area_limit=max(
                    per_day[0][k] + per_day[1][budget-k] for k in range(budget + 1)))
    return result


def explicit_only_report(scenes, budget, target):
    # Unmatched candidates have no budget cost. The registered reference set stays fixed.
    sensitivity = [replace(s, kind=np.where(s.kind == UNKNOWN, IGNORE, s.kind)) for s in scenes]
    rectangles = {}
    for arm in ARMS:
        for missing in ('reject', 'neutral'):
            frontier = build(sensitivity, arm, missing)
            rectangles[f'{arm}_{missing}'] = dict(
                max_reachable_ships_at_area_limit=frontier.at(budget)[0],
                minimum_explicit_nonship_at_recall80=frontier.minimum_for(target))
    return dict(budget_counts='explicit_nonship_only', reference_denominator='registered_ships_unchanged',
                rectangular_rules=rectangles, monotone_dominance_bounds=dominance_report(sensitivity, budget, target))


def greedy(scenes, former, arm, missing, witness):
    counts = Counter()
    if witness is not None:
        rd_edge, focus_edge = witness
        for scene in scenes:
            selected = (scene.rd >= rd_edge) & (focus_values(scene, arm, missing) > focus_edge)
            if not np.any(selected):
                continue
            rows = np.column_stack((scene.rd[selected], scene.coords[selected]))
            counts.update(k for _, k in former.mark(rows, scene.refs, scene.affine, scene.inverse))
    return {k: counts[k] for k in ('tp', 'explicit_nonship', 'unmatched', 'duplicate', 'ignored')}


def evaluate(root, source):
    scopes, former = load(root, source)
    lock = former.get(former.POLAR / 'thresholds.json')['locks']['aligned']['cal_recall80']
    result = {'days': list(DAYS), 'scopes': {}}
    for scope_name, scenes in scopes.items():
        print('Auditing', scope_name, flush=True)
        area = sum(s.area for s in scenes)
        ships = sum(s.ships for s in scenes)
        target = math.ceil(.8 * ships)
        budget = int(area // 1000)
        baseline = greedy(scenes, former, 'rd_only', 'neutral', (lock, -np.inf))
        result['scopes'][scope_name] = rec = dict(
            area_km2=area, ships=ships, target_ship_count=target, extra_limit=budget,
            baseline_locked_july=baseline, per_day={}, variants={},
            monotone_dominance_bounds=dominance_report(scenes, budget, target),
            explicit_nonship_only_sensitivity=explicit_only_report(scenes, budget, target))
        for scene in scenes:
            rec['per_day'][scene.day] = dict(ships=scene.ships, area_km2=scene.area,
                candidates=len(scene.rd), complete_candidates=int(scene.complete.sum()),
                positive_neighbors=int((scene.kind == SHIP).sum()),
                positive_neighbors_complete=int(((scene.kind == SHIP) & scene.complete).sum()))
        settings = [('rd_only', 'neutral')] + [(arm, missing) for arm in ARMS for missing in ('reject', 'neutral')]
        for arm, missing in settings:
            frontier = build(scenes, arm, missing)
            points = [frontier.at(cap) for cap in range(budget + 1)]
            local = [[build([s], arm, missing).at(cap)[0] for cap in range(budget + 1)] for s in scenes]
            rec['variants'][f'{arm}_{missing}'] = dict(
                max_reachable_ships_by_extra_limit=[n for n, _ in points],
                max_reachable_ships_at_any_budget=frontier.at(len(frontier.neg_rd))[0],
                minimum_guaranteed_extras_at_recall80=frontier.minimum_for(target),
                optimistic_ships_by_day_and_budget=dict(zip(DAYS, local)),
                max_reachable_ships_with_separate_date_thresholds_at_area_limit=max(
                    local[0][cap] + local[1][budget-cap] for cap in range(budget + 1)),
                greedy_witness_at_area_limit=greedy(scenes, former, arm, missing, points[-1][1]))
    full = result['scopes']['full']['baseline_locked_july']
    assert full['tp'] == 136 and sum(full[k] for k in ('explicit_nonship', 'unmatched', 'duplicate')) == 631
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--sources', type=Path, default=HERE.parent)
    parser.add_argument('--output', type=Path, default=HERE / 'results.json')
    args = parser.parse_args()
    result = evaluate(args.data, args.sources)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
