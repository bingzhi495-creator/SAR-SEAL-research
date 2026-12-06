"""Check the public frontier with direct enumeration and source-row reconstruction."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from math import isclose
import json

HERE = Path(__file__).resolve().parent
RESULT = HERE / 'results.json'


def load(path):
    return json.loads(path.read_bytes())


def replay_sources(source_receipts):
    origins = {}
    for path, receipt in source_receipts.items():
        data = (HERE.parent / path).read_bytes()
        assert len(data) == receipt['bytes'] and sha256(data).hexdigest() == receipt['sha256']
        origins[path] = json.loads(data)
    return origins


def row_source(origins, row):
    file, path = row['id'].split(':', 1)
    original = origins[file]
    for key in path.split('/'):
        original = original[key if isinstance(original, dict) else int(key)]
    return original


def compare_rows(rows, sources, area):
    votes = Counter()
    for row in rows:
        published = row_source(sources, row)
        breakdown = published['breakdown']
        assert row['tp'] == published['tp'] and row['billed'] == published['fp']
        assert row['historical_threshold'] == published['threshold']
        assert row['known_billed'] == row['explicit_nonship'] + row['duplicate']
        assert row['known_billed'] + row['unmatched'] == row['billed']
        assert isclose(row['billed_per_1000_km2'] * area, 1000 * row['billed'], abs_tol=1e-8)
        for role in ('tp', 'explicit_nonship', 'ignored', 'unmatched', 'duplicate'):
            assert row[role] == breakdown.get(role, 0)
            assert row[role] == sum(day.get(role, 0) for day in published['days'].values())
            assert all(row['role_totals_by_day'][key][role] == day.get(role, 0)
                       for key, day in published['days'].items())
        if row['family'] != 'canonical':
            votes[row['family']] += 1
    return dict(votes)


def frontier(rows, objectives):
    answer = []
    for point in rows:
        dominator = any(other['tp'] >= point['tp'] and all(other[key] <= point[key] for key in objectives)
                        and (other['tp'] > point['tp'] or any(other[key] < point[key] for key in objectives))
                        for other in rows)
        if not dominator:
            answer.append(point['id'])
    return sorted(answer)


def check_ceilings(table, rows, cost):
    for budget in table:
        eligible = sorted((-row['tp'], row[cost], row['id']) for row in rows if row[cost] <= budget['budget'])
        assert len(eligible) == budget['eligible_operating_rows']
        if eligible:
            tp, amount, _ = eligible[0]
            assert (-tp, amount) == (budget['max_tp'], budget['min_cost_at_max_tp'])
            assert [row for a, b, row in eligible if (a, b) == (tp, amount)] == budget['tied_points']
        else:
            assert budget['max_tp'] is None and budget['tied_points'] == []


def run():
    result = load(RESULT)
    rows = result['empirical_rows']
    assert len(rows) == len({r['id'] for r in rows}) == result['diagnostics']['evaluated_rows']
    assert not any(r['historical_arithmetic_gate'] for r in rows)
    assert result['protocol_sha256'] == sha256((HERE / 'PROTOCOL_ZH.md').read_bytes()).hexdigest()
    sources = replay_sources(result['source_receipts'])
    assert compare_rows(rows, sources, result['area_km2']) == result['inventory_by_family']
    fixed = [r for r in rows if r['operating_mode'] == 'earlier_calibrated_fixed']
    fronts = {'tp_vs_billed': (rows, ('billed',)), 'tp_vs_known_billed': (rows, ('known_billed',)),
              'tp_vs_billed_vs_explicit_nonship': (rows, ('billed', 'explicit_nonship')),
              'earlier_calibrated_tp_vs_billed': (fixed, ('billed',))}
    for key, (domain, objectives) in fronts.items():
        assert result['nondominated'][key] == frontier(domain, objectives)
    for key, table in result['measured_budget_frontiers'].items():
        domain = fixed if key.startswith('earlier_calibrated_') else rows
        cost = 'known_billed' if key.endswith('known_billed') else 'billed'
        check_ceilings(table, domain, cost)
    for key, domain in (('recall_floor_all', rows), ('recall_floor_earlier_calibrated_fixed', fixed)):
        for floor in result[key]:
            for cost in ('known_billed', 'billed', 'explicit_nonship'):
                best = min((r[cost] for r in domain if r['tp'] >= floor['min_tp']), default=None)
                assert best == floor[cost]['value']
    return dict(source_rows=len(rows), tested_frontiers=len(fronts), source_receipts=len(sources),
                verified_caps_and_floors=True, checked_roles_by_day=True,
                result_sha256=sha256(RESULT.read_bytes()).hexdigest(), measured_waveform_bytes=0)


if __name__ == '__main__':
    (HERE / 'verification.json').write_text(json.dumps(run(), indent=2, sort_keys=True) + '\n', encoding='utf8')
