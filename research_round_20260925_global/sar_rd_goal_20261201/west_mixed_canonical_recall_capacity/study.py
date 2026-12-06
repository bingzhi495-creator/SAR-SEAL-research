"""Rejoin the exact ordinary West operating point and audit fixed-band matching capacity."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from types import FunctionType
from unittest.mock import patch
import json
import runpy

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
EXACT = PUBLIC / 'west_mixed_exact_cross_track_replay'
STACK = PUBLIC / 'west_existing_gate_stack/study.py'
DAYS = ('20200824', '20200910')
WIDTHS = (.25, .5, 1.)
EXTRA = ('explicit_nonship', 'unmatched', 'duplicate')
ROLES = ('tp', *EXTRA, 'ignored')


def load(path):
    return json.loads(path.read_bytes())


def save(path, result):
    path.write_bytes((json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n').encode())


def match_capacity(neighbors, previous, rows, ships):
    """Augment a witnessed old matching, then independently verify cardinality."""
    rows = list(map(int, rows))
    if len(rows) != len(set(rows)) or not set(previous.values()) <= set(rows) or not set(previous) <= ships:
        raise ValueError('Rows must be unique and include the witnessed assignment')
    if len(set(previous.values())) != len(previous) or any(s not in neighbors[r] for s, r in previous.items()):
        raise ValueError('Invalid witnessed match')
    used = {r: s for s, r in previous.items()}
    edges = defaultdict(list)
    indices, indptr = [], [0]
    ship_order = {s: j for j, s in enumerate(sorted(ships))}
    for row in rows:
        for ship in neighbors[row]:
            edges[ship].append(row)
            indices.append(ship_order[ship])
        indptr.append(len(indices))

    def augment(ship, seen):
        for candidate in edges[ship]:
            if candidate in seen:
                continue
            seen.add(candidate)
            prior = used.get(candidate)
            if prior is None or augment(prior, seen):
                used[candidate] = ship
                return True
        return False

    for ship in sorted(ships - previous.keys()):
        augment(ship, set())
    matrix = csr_matrix((np.ones(len(indices), int), np.asarray(indices, dtype=int), np.asarray(indptr, dtype=int)),
                        shape=(len(rows), len(ships)))
    oracle = int(np.count_nonzero(maximum_bipartite_matching(matrix, perm_type='column') >= 0))
    kept = set(used.values())
    if len(kept) != oracle or not set(previous) <= kept:
        raise ValueError('Protected augmentation deviates from independent maximum matching')
    return dict(maximum=oracle, gained=len(kept - previous.keys()), old_identities_retained=len(previous),
                adjacent_missed_references=len(set(edges) - previous.keys()),
                original_matched_rows_witness=len(previous))


def fixed_counts(graph, cut, n, area, api, rank_inputs):
    marks = {day: g.mark(c) for day, (g, c) in graph.items()}
    return api.snapshot(rank_inputs(marks), cut, n, area), marks


def capture(project, data):
    """Intercept the read-only upstream callback, preserving all original receipts."""
    real_run_path = runpy.run_path
    exact = real_run_path(str(EXACT / 'study.py'))['replay']
    history = real_run_path(str(PUBLIC / 'west_fixed_history_at_strong_point/study.py'))
    origin = real_run_path(str(history['CATALOGUE']))['catalogue'](project)
    frames = {}

    def load_path(path, *args, **kwargs):
        item = real_run_path(path, *args, **kwargs)
        if Path(path) != STACK:
            return item
        old = item['run']

        def wrap(project, data, folder, *, observer=None):
            def observe(phase, radar, cfar, inputs, cuts, n, area):
                if phase == 'historical':
                    frames.update(inputs)
                observer(phase, radar, cfar, inputs, cuts, n, area)
            old(project, data, folder, observer=observe)

        wrapper = FunctionType(wrap.__code__, old.__globals__, closure=wrap.__closure__)
        wrapper.__kwdefaults__ = wrap.__kwdefaults__
        return {**item, 'run': wrapper}

    with patch.object(runpy, 'run_path', load_path):
        phases, scenes, _ = exact(project, data, data / 'west_opposite_track_measure_tmp')
    if set(frames) != set(DAYS):
        raise ValueError('Ordinary upstream callback did not provide both historical acquisitions')
    holdout, metadata = scenes['historical'], phases['historical']
    for day, (graph, scores, rejected) in frames.items():
        current = holdout[day]
        if graph is not current['graph']:
            raise ValueError('Upstream candidate graph differs from canonical baseline')
        original = scores['stacked']
        if not all(graph.order[tuple(v[1:])] == i for i, v in enumerate(original)):
            raise ValueError('Source score order and graph indices differ')
        prior, _ = history['history_masks'](origin[0], origin[2], {'real': origin[1]}, graph.positions)
        current['before_coherence'] = ~rejected['either'] & ~prior['real'][1]
        current['all_sorted_candidates'] = original
    return metadata, holdout


def capacity_for(frame, added):
    graph = frame['graph']
    base_marks = frame['marks']
    previous = {m[2]: m[3] for m in base_marks if m[1] == 'tp'}
    basis = [int(m[3]) for m in base_marks]
    rows = [*basis, *added.tolist()]
    graph_edges = [n for n, _ in graph.neighbors]
    missing = graph.ship_ids - previous.keys()
    result = match_capacity(graph_edges, previous, rows, graph.ship_ids)
    potential = graph.potential(basis)
    extras = Counter(kind for refs, kind in (graph.neighbors[i] for i in added) if not refs)
    new_edges = graph.potential(added)
    taken = sum(x[1] in EXTRA for x in base_marks)
    eligible_above = frame['all_sorted_candidates'][:, 0] >= frame['locked_cut']
    raw_above = graph.potential(np.flatnonzero(eligible_above))
    before_coherence = graph.potential(np.flatnonzero(eligible_above & frame['before_coherence']))
    result.update(original_alarms=len(basis), added_alarms=len(added), original_billed=taken,
                  added_alarms_with_ship_edges=sum(bool(graph_edges[i]) for i in added),
                  main_edges_to_undetected=len(potential & missing),
                  added_edges_to_undetected=len(new_edges & missing),
                  added_edges_to_undetected_exclusive_of_main=len((new_edges - potential) & missing),
                  missed_reference_route_counts={"missed_by_original":len(missing),
                      "near_fixed_output":len(potential & missing),
                      "near_any_above_cut_earlier_gates":len(before_coherence & missing),
                      "near_any_above_cut_before_earlier_gates":len(raw_above & missing),
                      "near_any_raw_candidate_at_any_score":len(graph.potential(np.arange(len(graph_edges))) & missing)},
                  new_fixed_roles={r: extras[r] for r in ('explicit_nonship', 'unmatched', 'ignored')},
                  minimum_billed_retaining_every_alarm=taken + len(added) - extras['ignored'] - result['gained'])
    return result


def run(project, data):
    phase, frames = capture(project, data)
    radar, cut, n, area = frames['scoring']
    api = radar.engine.earlier_score
    ranking = radar.engine.rank_inputs
    vh = runpy.run_path(str(PUBLIC / 'west_short_cnn_scene/vh_reader.py'))['support_only']
    result = {}
    for day in DAYS:
        f = frames[day]
        f['locked_cut'] = cut
        a = f['all_sorted_candidates']
        f['band'] = (a[:, 0] >= cut - max(WIDTHS)) & (a[:, 0] < cut)
        f['raw_native_ready'] = np.zeros(len(a), bool)
        eligible = np.flatnonzero(f['band'] & f['before_coherence'])
        f['raw_native_ready'][eligible] = vh(radar, project, data, day, a[eligible, 1:], pulses=128, columns=33)
        print(day, len(eligible), int(f['raw_native_ready'].sum()), flush=True)
    schema = {'any_original_candidate': lambda f: f['band'],
              'passed_original_native_and_history_gates': lambda f: f['band'] & f['before_coherence'],
              'passed_gates_and_local_128x33_vh_reader': lambda f: f['band'] & f['before_coherence'] & f['raw_native_ready']}
    result['existing_alarms_only'] = {day: capacity_for(frames[day], np.empty(0, int)) for day in DAYS}
    for width in WIDTHS:
        label = f'{width:.2f}'
        result[label] = {}
        for scope, select in schema.items():
            scenarios, role_changes, facts = {}, {}, {}
            for day in DAYS:
                f = frames[day]
                calls = f['all_sorted_candidates']
                added = np.flatnonzero(select(f) & (calls[:, 0] >= cut - width))
                facts[day] = capacity_for(f, added)
                base_capacity = result['existing_alarms_only'][day]['maximum']
                facts[day]['minimum_new_candidates_to_reach_maximum'] = facts[day]['maximum'] - base_capacity
                scenarios[day] = (f['graph'], np.concatenate((f['calls'], calls[added])))
            counts, decisions = fixed_counts(scenarios, cut - width, n, area, api, ranking)
            for day in DAYS:
                orig = {m[2] for m in frames[day]['marks'] if m[1] == 'tp'}
                new = {m[2] for m in decisions[day] if m[1] == 'tp'}
                if not orig <= new:
                    raise ValueError('Appending strictly lower scores must retain all original matched identities')
                role_changes[day] = dict(new_matched=len(new-orig), lost=len(orig-new),
                                         added_counts={r: counts['days'][day].get(r, 0) - phase['baseline']['days'][day].get(r, 0)
                                                       for r in ROLES})
            result[label][scope] = dict(by_day=facts, standard_score_order=counts, identity_changes=role_changes,
                maximum_with_all_original_identities=sum(row['maximum'] for row in facts.values()),
                minimum_billed_retaining_every_alarm=sum(row['minimum_billed_retaining_every_alarm'] for row in facts.values()))
    return dict(baseline=phase['baseline'], reference_ships=n, area_km2=area, historical_only=True,
                formal_confirmation_scored=False, novel_image_or_waveform_download_bytes=0,
                existing_public_coherence_response_bytes=phase['coherence_public_bytes'],
                detailed=result)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('project', type=Path)
    cli.add_argument('data', type=Path)
    cli.add_argument('--verify', action='store_true')
    args = cli.parse_args()
    result = run(args.project.resolve(), args.data.resolve())
    path = HERE / 'results.json'
    if args.verify:
        if result != load(path):
            raise ValueError('Independent capacity result changed')
    else:
        save(path, result)


if __name__ == '__main__':
    main()
