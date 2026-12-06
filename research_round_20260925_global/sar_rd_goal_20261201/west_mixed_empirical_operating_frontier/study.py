"""Reconcile measured West alarms from ordinary aggregate receipts only."""

from collections import Counter, defaultdict
from hashlib import sha256
from math import ceil, floor, isclose
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ('20200824', '20200910')
ROLES = ('tp', 'explicit_nonship', 'unmatched', 'duplicate', 'ignored')
SOURCE = 'west_coherence_support_release/results.json'
TARGET_RECALL = .8
TARGET_PRECISION = .9
REFERENCE_AREA_RATE = 1.0
FLOORS = (100, 110, 120, 125, 130, 131, 132, 133, 134, 135, 140, 149)
BILLED_BUDGETS = (3, 30, 50, 75, 100, 125, 150, 175, 195, 207, 400, 750)
KNOWN_BUDGETS = (0, 1, 2, 3, 5, 10, 15, 20, 25, 28, 29, 30, 35, 45)
FILES = {
    'west_mixed_32x17_spectral/results.json': ('native_spectral', 'baseline', 'policies'),
    'west_mixed_short_spectral/results.json': ('native_spectral', 'baseline', 'policy'),
    'west_mixed_spectral_frozen/results.json': ('native_spectral', 'source_baseline', 'results'),
    'west_mixed_8x9_phase_closure/results.json': ('native_phase', 'source_baseline', 'results'),
    'west_mixed_aperture_phase_transport/results.json': ('native_phase', 'source_baseline', 'domains'),
    'west_mixed_bathymetry_recheck/results.json': ('bathymetry', 'baseline', None),
    'west_mixed_exact_cross_track_replay/results.json': ('repeat_view', 'baseline', None),
    'west_mixed_high_order_azimuth_power/results.json': ('focused_direction', 'baseline', 'rematched'),
    'west_mixed_high_order_azimuth_power/sigma_results.json': ('focused_direction', None, None),
    'west_mixed_relative_doppler/results.json': ('relative_doppler', 'baseline', 'comparisons'),
    'west_mixed_narrow_guard/results.json': ('subthreshold_admission', 'baseline', 'arms'),
    'west_mixed_narrow_joint_controls/results.json': ('subthreshold_admission', 'baseline', 'branches'),
    'west_mixed_canonical_recall_capacity/results.json': ('subthreshold_admission', 'baseline', 'detailed'),
}
ORACLE = 'west_mixed_nested_window_oracle/results.json'
COUNTERFACTUAL = 'west_mixed133_overlap_counterfactual/receipt.json'


def read(path, sources):
    raw = (PUBLIC / path).read_bytes()
    sources[path] = dict(bytes=len(raw), sha256=sha256(raw).hexdigest())
    return json.loads(raw)


def counts(records):
    if set(records) - set(ROLES):
        raise ValueError('unexpected role')
    return {role: records.get(role, 0) for role in ROLES}


def normalize(point, baseline, references, area, category, selection, component, description,
              ship_changes=None):
    if set(point['days']) != set(DAYS):
        raise ValueError(f'evaluation days differ at {description}')
    dates = {day: counts(point['days'][day]) for day in DAYS}
    totals = counts(point['breakdown'])
    assert totals == {role: sum(dates[d][role] for d in DAYS) for role in ROLES}
    tp = point['tp']
    billed = point['fp']
    known = totals['explicit_nonship'] + totals['duplicate']
    assert totals['tp'] == tp and known + totals['unmatched'] == billed
    numerical_screen = (tp / references >= TARGET_RECALL and tp / (tp + billed) >= TARGET_PRECISION
                        and billed <= floor(area * REFERENCE_AREA_RATE / 1000))
    assert point['accepted'] == numerical_screen
    assert isclose(point['recall'], tp / references, abs_tol=1e-12)
    assert isclose(point['precision'], tp / (tp + billed), abs_tol=1e-12)
    assert isclose(point['extra_per_1000_km2'], billed * 1_000 / area, abs_tol=1e-12)
    if component != 'admission':
        assert point['threshold'] == baseline['threshold']
    if ship_changes is not None:
        for day, change in ship_changes.items():
            assert dates[day]['tp'] - baseline['days'][day]['tp'] == change['gained'] - change['lost']
    return dict(id=description, family=category, stage=component, operating_mode=selection,
                tp=tp, billed=billed, known_billed=known, explicit_nonship=totals['explicit_nonship'],
                unmatched=totals['unmatched'], duplicate=totals['duplicate'], ignored=totals['ignored'],
                recall=point['recall'], precision=point['precision'], billed_per_1000_km2=point['extra_per_1000_km2'],
                historical_threshold=point['threshold'], role_totals_by_day=dates, baseline_ship_changes=ship_changes,
                historical_arithmetic_gate=numerical_screen)


def points(obj, path=()):
    if isinstance(obj, dict):
        if 'point' in obj:
            yield path + ('point',), obj['point'], obj
            return
        if 'standard_score_order' in obj:
            yield path + ('standard_score_order',), obj['standard_score_order'], obj
            return
        if 'breakdown' in obj and 'tp' in obj and 'fp' in obj:
            yield path, obj, {}
            return
        for key, value in obj.items():
            yield from points(value, path + (key,))
    if isinstance(obj, list):
        for index, value in enumerate(obj):
            yield from points(value, path + (str(index),))


def runs(obj, filename, root):
    if root is not None:
        yield from points(obj[root], (root,))
        return
    if 'bathymetry' in filename:
        for key in ('frozen', 'threshold_diagnostic'):
            yield from points(obj[key], (key,))
    elif 'cross_track' in filename:
        for key in ('bounded_linear_demotion', 'hard_diagnostic_veto'):
            yield from points(obj[key], (key,))
    else:
        for key in ('common_dn', 'common_sigma_nought'):
            yield from points(obj[key]['rematched'], (key, 'rematched'))


def changes(row):
    for key in ('ship_identities', 'true_ship_identities', 'identities', 'identity_loss'):
        if key in row:
            return row[key]
    if 'identity_changes' in row:
        return {day: dict(gained=item['new_matched'], lost=item['lost'])
                for day, item in row['identity_changes'].items()}
    if 'by_day' in row and all('gained_ship_identities' in row['by_day'].get(day, {}) for day in DAYS):
        return {day: dict(gained=row['by_day'][day]['gained_ship_identities'],
                          lost=row['by_day'][day]['lost_ship_identities']) for day in DAYS}
    return None


def mode(family, path):
    if family in ('native_spectral', 'native_phase'):
        return 'earlier_calibrated_fixed' if path[-2] == 'fixed' else 'fixed_daily_quantity'
    if family == 'relative_doppler':
        return 'physically_fixed_historical' if path[-2] == 'fixed' else 'fixed_daily_quantity'
    if family == 'bathymetry':
        return 'earlier_calibrated_fixed' if path[0] == 'frozen' else 'historical_depth_sweep'
    if family in ('repeat_view', 'focused_direction'):
        return 'physically_fixed_historical'
    if path[0] == 'detailed':
        return 'full_admission_by_band'
    if path[0] == 'arms' and path[1] == 'fixed_guard':
        return 'earlier_calibrated_fixed'
    if path[1] in ('whole_310', 'full_310', 'common_waveform'):
        return 'full_admission_by_band'
    if path[0] == 'branches' and path[1] == 'fixed':
        return 'earlier_calibrated_fixed'
    return 'fixed_daily_quantity'


def candidate_points(source_hashes, baseline, references, area):
    rows = []
    for filename, (family, baseline_key, root) in FILES.items():
        data = read(filename, source_hashes)
        assert data.get('formal_confirmation_scored', False) is False
        assert data.get('formal_scored_km2', 0) == 0
        if baseline_key is not None:
            assert data[baseline_key] == baseline, filename
        else:
            assert all(data[k]['baseline'] == baseline for k in ('common_dn', 'common_sigma_nought'))
        for path, original, record in runs(data, filename, root):
            if path[:2] == ('results', 'original_overlap'):
                continue
            detail = f'{filename}:{"/".join(path)}'
            stage = 'admission' if family == 'subthreshold_admission' else 'veto'
            rows.append(normalize(original, baseline, references, area, family, mode(family, path), stage,
                                  detail, changes(record)))
    return rows


def objective(row, keys):
    return (-row['tp'], *(row[k] for k in keys))


def front(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[objective(row, keys)].append(row['id'])
    nondom = []
    for current, ids in grouped.items():
        if not any(a != current and all(n <= m for n, m in zip(a, current)) for a in grouped):
            nondom.extend(ids)
    return sorted(nondom)


def envelope(rows, cost, caps):
    output = []
    for cap in caps:
        allowed = [row for row in rows if row[cost] <= cap]
        if allowed:
            max_tp = max(row['tp'] for row in allowed)
            best_cost = min(row[cost] for row in allowed if row['tp'] == max_tp)
            ties = [r['id'] for r in allowed if r['tp'] == max_tp and r[cost] == best_cost]
            output.append(dict(budget=cap, eligible_operating_rows=len(allowed), max_tp=max_tp,
                               min_cost_at_max_tp=best_cost, tied_points=sorted(ties)))
        else:
            output.append(dict(budget=cap, eligible_operating_rows=0, max_tp=None,
                               min_cost_at_max_tp=None, tied_points=[]))
    return output


def floor_summary(rows, required):
    counts_by_cost = {}
    for cost in ('billed', 'explicit_nonship', 'known_billed'):
        admissible = [r for r in rows if r['tp'] >= required]
        if admissible:
            best = min(r[cost] for r in admissible)
            winners = [x for x in admissible if x[cost] == best]
            counts_by_cost[cost] = dict(value=best, points=[r['id'] for r in winners])
        else:
            counts_by_cost[cost] = dict(value=None, points=[])
    return dict(min_tp=required, **counts_by_cost)


def overlap_range(a, b, population):
    assert 0 <= max(a, b) <= population
    return [max(0, a + b - population), min(a, b)]


def example_overlap(rows, baseline):
    # These two arms are specified by their source path, regardless of the frontier result.
    examples = ('west_mixed_32x17_spectral/results.json:policies/common_32_and_64x33/results/zero/branches/0.05/point',
                'west_mixed_exact_cross_track_replay/results.json:bounded_linear_demotion/opposite/point')
    chosen = [next(row for row in rows if row['id'] == key) for key in examples]
    per_day = {}
    for day in DAYS:
        shared_baseline = baseline['days'][day]['tp']
        a, b = (row['baseline_ship_changes'][day] for row in chosen)
        lost_overlap = overlap_range(a['lost'], b['lost'], shared_baseline)
        per_day[day] = dict(a_lost=a['lost'], b_lost=b['lost'], intersection=lost_overlap,
                            union=[a['lost'] + b['lost'] - n for n in reversed(lost_overlap)])
    return dict(arms=examples, by_day=per_day,
                intersection=[sum(x['intersection'][i] for x in per_day.values()) for i in range(2)],
                union=[sum(x['union'][i] for x in per_day.values()) for i in range(2)],
                alarm_identities_not_replayed=True, known_nonship_alarm_intersection_unavailable=True,
                combined_detection_result_not_computed=True)


def compare_budget_paths(source_hashes, baseline, references, area):
    ordinary = read(ORACLE, source_hashes)
    assert ordinary['baseline'] == baseline and ordinary['oracle_uses_evaluation_roles']
    out = {}
    for window in ('strict_64x33', 'strict_32x17', 'parent_8x9', 'parent_8x9_pm1_union'):
        out[window] = {}
        for arm in ('known_nonships_only', 'all_billed_roles'):
            node = ordinary['retrospective_oracles'][window][arm]
            out[window][arm] = normalize(node['point'], baseline, references, area, 'oracle', 'roles_given',
                                        'veto', f'{ORACLE}:{window}/{arm}', changes(node))
    counter = read(COUNTERFACTUAL, source_hashes)
    assert counter['area_km2'] == area and counter['reference_ships'] == references
    assert (counter['strong_point']['TP'], counter['strong_point']['charged']) == (133, 207)
    return dict(role_oracles=out,
                aggregate_facility_counterfactual=counter['counterfactuals']['local_COH12_at_known_sites_exact'])


def run():
    source_hashes = {}
    parent = read(SOURCE, source_hashes)
    baseline = parent['points']['released_true']
    references = parent['reference_ships']
    area = parent['area_km2']
    assert (baseline['tp'], baseline['fp'], references, area) == (133, 207, 165, 3207.8956)
    minimum_tp = ceil(TARGET_RECALL * references)
    budget = floor(area * REFERENCE_AREA_RATE / 1000)
    base_row = normalize(baseline, baseline, references, area, 'canonical', 'earlier_calibrated_fixed',
                         'baseline', f'{SOURCE}:points/released_true')
    new_rows = candidate_points(source_hashes, baseline, references, area)
    rows = [base_row, *new_rows]
    fixed = [r for r in rows if r['operating_mode'] == 'earlier_calibrated_fixed']
    assert not any(r['tp'] >= minimum_tp and r['billed'] <= budget for r in rows)
    family = sorted({r['family'] for r in new_rows})
    unique = {(r['tp'], r['billed'], r['explicit_nonship'], r['duplicate'], r['unmatched']) for r in rows}
    diagnostics = dict(family_count=len(family), evaluated_rows=len(rows), unique_pooled_role_tuples=len(unique),
                       roles_are_not_paired_sets=True, historical_diagnostics_only=True,
                       threshold_selected=False, new_physical_waveform_bytes=0, new_formal_scored_area_km2=0)
    return dict(baseline=base_row, area_km2=area, reference_ships=references,
                engineering_targets=dict(ship_min=minimum_tp, precision_min=TARGET_PRECISION, billed_max=budget),
                diagnostics=diagnostics, empirical_rows=rows, source_receipts=source_hashes,
                protocol_sha256=sha256((HERE / 'PROTOCOL_ZH.md').read_bytes()).hexdigest(),
                inventory_by_family=dict(Counter(r['family'] for r in new_rows)),
                inventory_by_mode=dict(Counter(r['operating_mode'] for r in new_rows)),
                nondominated={
                    'tp_vs_billed': front(rows, ('billed',)),
                    'tp_vs_known_billed': front(rows, ('known_billed',)),
                    'tp_vs_billed_vs_explicit_nonship': front(rows, ('billed', 'explicit_nonship')),
                    'earlier_calibrated_tp_vs_billed': front(fixed, ('billed',)),
                },
                recall_floor_all=[floor_summary(rows, n) for n in FLOORS],
                recall_floor_earlier_calibrated_fixed=[floor_summary(fixed, n) for n in FLOORS],
                minimum_tp_by_family={f: floor_summary([r for r in new_rows if r['family'] == f], minimum_tp)
                                      for f in family},
                drop_one_family_at_minimum_tp={f: floor_summary([r for r in rows if r['family'] != f], minimum_tp)
                                               for f in family},
                measured_budget_frontiers={
                    'all_billed': envelope(rows, 'billed', BILLED_BUDGETS),
                    'known_billed': envelope(rows, 'known_billed', KNOWN_BUDGETS),
                    'earlier_calibrated_all_billed': envelope(fixed, 'billed', BILLED_BUDGETS),
                    'earlier_calibrated_known_billed': envelope(fixed, 'known_billed', KNOWN_BUDGETS),
                },
                previously_measured_role_oracles=compare_budget_paths(source_hashes, baseline, references, area),
                ship_loss_overlap_example=example_overlap(rows, baseline))


if __name__ == '__main__':
    (HERE / 'results.json').write_text(json.dumps(run(), indent=2, sort_keys=True) + '\n', encoding='utf8')
