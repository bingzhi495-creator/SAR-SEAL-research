"""Spend a removed history alarm on one real same-scene RD alternative."""

import argparse
from collections import Counter, deque
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SOURCE = PUBLIC / 'west_stationary_center_coherence'
HISTORY = PUBLIC / 'west_fixed_history_at_strong_point'
FILES = ('lock.json', 'results.json')
WIDTHS = (.5, 1., 2.)
DEPTH = (1, 2)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def catalogue_features(history, xyz):
    tree, labels, dates = history
    nonship_rows = np.flatnonzero(labels == 'nonship')
    sites = tree.data[nonship_rows]
    known = cKDTree(sites)
    closest, nearest = known.query(xyz)
    pair = known.query_pairs(100., output_type='ndarray').T
    _, clusters = connected_components(coo_matrix((np.ones(pair.shape[1]), pair),
                                                  shape=(len(sites), len(sites))), directed=False)
    counts = [len(set(dates[i])) if len(i) and np.all(labels[i] == 'nonship') else 0
              for i in tree.query_ball_point(xyz, 200.)]
    return SimpleNamespace(sites=sites, nearest=nearest, safest=closest > 200.,
                           station=clusters[nearest], votes=np.asarray(counts))


def alternatives(daily, anchor):
    historic = daily.sites[daily.nearest[anchor]]
    shift = daily.points - daily.points[anchor]
    scale = np.linalg.norm(shift, axis=1)
    radial = daily.points[anchor] - historic
    radial_length = np.linalg.norm(radial)
    if radial_length < 1e-6:
        return np.array([], dtype=int), np.array([], dtype=int)
    dot = (shift @ radial) / (np.maximum(scale, 1.) * radial_length)
    away = np.linalg.norm(daily.points - historic, axis=1) >= radial_length + 100.
    active = daily.eligible & (scale >= 240.) & (scale <= 600.)

    def order(mask):
        idx = np.flatnonzero(mask)
        return idx[np.argsort(-daily.rows[idx, 0], kind='stable')]

    return order(active & away & (dot > .5)), order(active & (abs(dot) <= .5))


def pick_replacements(bank):
    used_sites, used_rows = set(), set()
    picks = []
    for anchor, site, out, _ in bank:
        if site in used_sites:
            continue
        choice = next((i for i in out if i not in used_rows), None)
        if choice is not None:
            picks.append((anchor, int(choice)))
            used_sites.add(site)
            used_rows.add(choice)
    return picks


def matched_replacements(bank):
    used_sites, used_true, used_tangent = set(), set(), set()
    actual, control = [], []
    for anchor, site, outward, tangent in bank:
        if site in used_sites:
            continue
        first = next((i for i in outward if i not in used_true), None)
        second = next((i for i in tangent if i not in used_tangent), None)
        if first is None or second is None:
            continue
        actual.append((anchor, int(first)))
        control.append((anchor, int(second)))
        used_sites.add(site)
        used_true.add(first)
        used_tangent.add(second)
    assert [i for i, _ in actual] == [j for j, _ in control]
    return actual, control


def bank_for(daily, threshold, depth, width):
    daily.eligible = (daily.keep & daily.safest & (daily.rows[:, 0] < threshold)
                      & (daily.rows[:, 0] >= threshold - width))
    drop = daily.active & (daily.votes >= depth)
    anchors = np.flatnonzero(drop)
    anchors = anchors[np.argsort(-daily.rows[anchors, 0], kind='stable')]
    bank = [(int(i), int(daily.station[i]), *alternatives(daily, i)) for i in anchors]
    main, control = matched_replacements(bank)
    exploratory = pick_replacements(bank)
    counts = dict(eligible_candidates=int(daily.eligible.sum()), history_rejected=len(anchors),
                  history_sites=len({v[1] for v in bank}), with_outward=sum(bool(len(v[2])) for v in bank),
                  with_tangent=sum(bool(len(v[3])) for v in bank),
                  with_both=sum(bool(len(v[2]) and len(v[3])) for v in bank), matched_sites=len(main))
    return drop, {'deletion': [], 'outward': main, 'tangent': control, 'outward_any': exploratory}, bank, counts


def render(daily, base, cutoff, drop, pairs):
    new = np.array([i for _, i in pairs], dtype=int)
    keep = np.flatnonzero(daily.active & ~drop)
    output = daily.rows[np.r_[keep, new]].copy()
    output[len(keep):, 0] = cutoff
    mark = daily.graph.mark(output)
    ids = base.identities(mark)
    admitted = set(new)
    rejected = set(np.flatnonzero(drop))
    counts = dict(added=len(new), removed=int(drop.sum()), lost=len(daily.ids - ids),
                  gained=len(ids - daily.ids),
                  added_roles=dict(Counter(role for _, role, _, idx in mark if idx in admitted)),
                  removed_roles=dict(Counter(role for _, role, _, idx in daily.original if idx in rejected)))
    assert len(output) <= int(daily.active.sum())
    return mark, counts


def best_possible(graph, old_rows, bank):
    """A flow with one live alternative per history station and alarm."""
    left = np.array(old_rows, dtype=int)
    ship = {k: i for i, k in enumerate(sorted(graph.ship_ids))}

    def old_cardinality(rows):
        edges = [(i, ship[k]) for i, row in enumerate(rows) for k in graph.neighbors[row][0]]
        ii, jj = zip(*edges) if edges else ([], [])
        mat = coo_matrix((np.ones(len(ii)), (ii, jj)), shape=(len(rows), len(ship))).tocsr()
        return int((maximum_bipartite_matching(mat, perm_type='column') >= 0).sum())

    site_options = {}
    for _, site, outward, _ in bank:
        site_options.setdefault(site, set()).update(
            int(i) for i in outward if graph.neighbors[i][0])
    pair_map = {}
    for site, candidates in site_options.items():
        for i in candidates:
            pair_map.setdefault(i, set()).add(site)
    nodes = {}

    def index(tag, value):
        return nodes.setdefault((tag, int(value)), len(nodes))

    source, sink = index('start', 0), index('stop', 0)
    edges = []
    for row in left:
        if graph.neighbors[row][0]:
            upstream = index('old', row)
            edges.append((source, upstream))
            for ref in graph.neighbors[row][0]:
                edges.append((upstream, index('ship', ref)))
    for row, eligible_sites in pair_map.items():
        entry, leave = index('enter', row), index('leave', row)
        edges.append((entry, leave))
        for site in eligible_sites:
            station = index('station', site)
            edges.extend(((source, station), (station, entry)))
        for ref in graph.neighbors[row][0]:
            edges.append((leave, index('ship', ref)))
    for key in ship:
        node = nodes.get(('ship', key))
        if node is not None:
            edges.append((node, sink))
    adjacency = [set() for _ in nodes]
    for i, j in edges:
        adjacency[i].add(j)
    achieved = 0
    while True:
        pending = deque([source])
        parents = {source: source}
        while pending and sink not in parents:
            node = pending.popleft()
            for nxt in sorted(adjacency[node]):
                if nxt not in parents:
                    parents[nxt] = node
                    pending.append(nxt)
        if sink not in parents:
            break
        node = sink
        while node != source:
            previous = parents[node]
            adjacency[previous].remove(node)
            adjacency[node].add(previous)
            node = previous
        achieved += 1
    retained = old_cardinality(left)
    assert retained <= achieved <= len(ship)
    return dict(removed_point_maximum=retained, with_outward_maximum=achieved,
                geometric_increase=achieved - retained, distinct_near_ship_alternatives=len(pair_map),
                station_groups_with_possible_ship=sum(bool(values) for values in site_options.values()))


def run(project, data, result):
    base = SimpleNamespace(**runpy.run_path(str(SOURCE / 'study.py')))
    held = base.load('west_held_multitaper_line/study.py')
    affinity = base.load('west_split_spectrum_affinity/study.py')
    support = base.load('west_native_pulse_influence/study.py')
    stack = base.load('west_existing_gate_stack/study.py')
    catalog = base.load('west_facility_conditional/history.py').catalogue(project.resolve())
    history_index = {d: dict(Counter(catalog[1][catalog[2] == d])) for d in sorted(set(catalog[2]))}
    assert history_index == read(PUBLIC / 'historical_site_replay/calibration.json')['inventory']['by_day']

    def observer(phase, rank, cfar, frames, cuts, n, area):
        early = phase == 'calibration'
        left = result / FILES[0]
        if not early:
            assert left.is_file()
        filename = FILES[not early]
        source = read(base.AFFINITY / filename)
        cut = cuts['stacked']
        batches, _, target = base.current_candidates(rank, frames, cut, project, data, source, held, affinity, support)
        baseline = {d: g.mark(actual) for d, (g, _, actual) in batches.items()}
        initial = {d: base.identities(g.mark(high)) for d, (g, high, _) in batches.items()}
        assert held.snapshot(rank.engine, baseline, cut, n, area, initial) == target
        old_history = read(HISTORY / filename)
        daily = {}
        inherited_baselines = {depth: {} for depth in DEPTH}
        for day, (graph, _, actual) in batches.items():
            g, values, flags = frames[day]
            rows = values['stacked']
            assert graph is g and len(rows) == len(g.positions)
            assert all(g.order[tuple(row[1:])] == i for i, row in enumerate(rows))
            present = np.zeros(len(rows), dtype=bool)
            present[[g.order[tuple(row[1:])] for row in actual]] = True
            metadata = catalogue_features(catalog, g.positions)
            keep = ~flags['either']
            daily[day] = SimpleNamespace(**vars(metadata), graph=g, rows=rows, points=g.positions,
                                         active=present, keep=keep, original=baseline[day],
                                         ids=base.identities(baseline[day]))
            for depth in DEPTH:
                inherited_baselines[depth][day] = g.mark(rows[keep & (rows[:, 0] >= cut) & (metadata.votes < depth)])

        def snapshot(marks):
            return rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(marks), cut, n, area)

        for depth in DEPTH:
            assert snapshot(inherited_baselines[depth]) == old_history['options'][f'real{depth}']['frozen']
        assert snapshot(baseline) == target['point']
        deletions, actions, coverage, upper = {}, {}, {}, {}
        for depth in DEPTH:
            name = str(depth)
            actions[name], coverage[name], upper[name] = {}, {}, {}
            for width in WIDTHS:
                key = str(width)
                coverage[name][key], upper[name][key] = {}, {}
                trial = {}
                for day, one in daily.items():
                    drop, choices, bank, note = bank_for(one, cut, depth, width)
                    coverage[name][key][day] = note
                    for arm, pairs in choices.items():
                        marks, stats = render(one, base, cut, drop, pairs)
                        trial.setdefault(arm, {})[day] = (marks, stats)
                    if not early:
                        upper[name][key][day] = best_possible(one.graph, np.flatnonzero(one.active & ~drop), bank)
                aggregate = {arm: dict(point=snapshot({d: mark for d, (mark, _) in details.items()}),
                                       identity={d: stats for d, (_, stats) in details.items()})
                             for arm, details in trial.items()}
                if name in deletions:
                    assert deletions[name] == aggregate['deletion']
                deletions[name] = aggregate.pop('deletion')
                actions[name][key] = aggregate
        summary = dict(baseline=target['point'], history_dates=history_index, standalone_deletion=deletions,
                       reassignment=actions, coverage=coverage, protocol_sha256=digest(HERE / 'PROTOCOL_ZH.md'),
                       affinity_sha256=digest(base.AFFINITY / filename), formal_confirmation_scored=False)
        if early:
            feasible = [d for d in DEPTH if not any(q['lost'] for q in deletions[str(d)]['identity'].values())]
            depth = min(feasible, key=lambda d: (deletions[str(d)]['point']['fp'], -d), default=None)
            choices = {}
            for arm in ('outward', 'tangent', 'outward_any'):
                valid = []
                if depth is not None:
                    delete = deletions[str(depth)]['point']
                    for width in WIDTHS:
                        v = actions[str(depth)][str(width)][arm]
                        q = v['point']
                        beneficial = (q['tp'] >= delete['tp'] and q['fp'] <= delete['fp'] and
                                      (q['tp'] > delete['tp'] or q['fp'] < delete['fp']))
                        if beneficial and not any(z['lost'] for z in v['identity'].values()):
                            valid.append((-q['tp'], q['fp'], width))
                choices[arm] = min(valid)[-1] if valid else None
            summary['late_read_before_lock'] = False
        else:
            locked = read(left)
            depth, choices = locked['selected_depth'], locked['selected_width']
            summary.update(ideal_station_budget=upper, lock_sha256=digest(left))
        active = {'pure': target['point']}
        if depth is not None:
            active['deletion'] = deletions[str(depth)]['point']
            for arm, w in choices.items():
                active[arm] = deletions[str(depth)]['point'] if w is None else actions[str(depth)][str(w)][arm]['point']
        summary.update(selected_depth=depth, selected_width=choices, selected_points=active)
        rank.engine.save(result / filename, summary)
        print(phase, depth, choices, {arm: (q['tp'], q['fp']) for arm, q in active.items()}, flush=True)

    with TemporaryDirectory(prefix='west_neighbor_anchor_', dir=result) as tmp:
        out = Path(tmp)
        stack.run(project, data, out, observer=observer)
        for name in FILES:
            assert (out / name).read_bytes() == (base.STACK / name).read_bytes(), name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    assert all((HERE / name).exists() == args.verify for name in FILES)
    with TemporaryDirectory(prefix='west_history_reassignment_', dir=args.data) as scratch:
        dest = Path(scratch)
        run(args.project, args.data, dest)
        for name in FILES:
            if args.verify:
                assert (dest / name).read_bytes() == (HERE / name).read_bytes(), name
            else:
                (dest / name).replace(HERE / name)
    if args.verify:
        report = dict(byte_exact={name: digest(HERE / name) for name in FILES}, formal_confirmation_scored=False)
        (HERE / 'verification.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
