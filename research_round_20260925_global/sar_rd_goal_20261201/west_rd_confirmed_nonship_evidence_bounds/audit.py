"""Verify historical nonship evidence bounds from ordinary aggregate receipts only."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
INPUTS = {
    'current': 'west_branch_specific_native_apertures/results.json',
    'union': 'west_adaptive_two_flank_transfer/results.json',
    'parent': 'west_retained_alarm_audit/results.json',
    'source': 'manual_review_coverage/coverage.json',
    'recurrence': 'west_retained_public_nonship_admission/results.json',
    'direction': 'west_directional_flank_holdout/results.json',
    'slope': 'west_adaptive_guard_ridge_prediction/results.json',
}


def interval(count, available, selected):
    """Bound the category among selected rows without knowing the row intersection."""
    assert 0 <= count <= available and 0 <= selected <= available
    return [max(0, count - (available - selected)), min(count, selected)]


def summarize(root):
    receipts, digests = {}, {}
    for name, filename in INPUTS.items():
        blob = (root / filename).read_bytes()
        receipts[name] = json.loads(blob)
        digests[filename] = sha256(blob).hexdigest()
    union = receipts['union']['additional']['either_gate']
    schedule = receipts['current']['additional']
    current = schedule['scores']['pooled64_ridge_longest']
    assert current['point'] == union['point'] == schedule['scores']['all_longest']['point']
    parent = receipts['parent']['inherited']
    for k in ('tp', 'fp', 'days', 'breakdown', 'threshold'):
        assert parent[k] == receipts['union']['baseline']['point'][k]
    assert not any(receipts[n]['formal_confirmation_scored'] for n in ('current', 'union', 'parent', 'recurrence'))
    point = current['point']
    recurrence = receipts['recurrence']
    removed = 0
    details = {}
    same_side_ship_higher = same_side_ship_read = 0
    source_strata = ('HIGH__ais/manual', 'HIGH__ais', 'MEDIUM__manual', 'MEDIUM__ais/manual')
    for day, after in point['days'].items():
        before = parent['days'][day]
        day_receipt = current['by_day'][day]
        withdrawn = day_receipt['withdrawn']
        d = union['by_day'][day]
        assert d['lost'] == d['gained'] == day_receipt['lost'] == day_receipt['gained'] == 0
        assert schedule['withdrawal_changes'][day]['pooled64_ridge_longest'] == dict(
            old_only={}, new_only={}, both=withdrawn)
        assert d['removed'] == sum(withdrawn.values()) and d['removed_explicit_nonship'] == withdrawn['explicit_nonship']
        for role, count in before.items():
            assert count - after.get(role, 0) == withdrawn.get(role, 0)
        b, n = before['explicit_nonship'], after['explicit_nonship']
        removed += b - n
        link = receipts['parent']['association'][day]
        nearest = link['known_nonship_linkage']
        assert nearest['alarm_rows'] == nearest['unique_nearest_references'] == b
        assert nearest['references_with_multiple_alerts'] == 0
        source = receipts['source'][day]['effective_joint_water']['nonship']
        assert source['references'] == sum(source.get(k, 0) for k in source_strata)
        assert source['with_human_discovery_source'] == source['references'] - source.get('HIGH__ais', 0)
        metadata = {k: interval(source.get(k, 0), source['references'], n) for k in source_strata}
        metadata['human_discovery'] = interval(source['with_human_discovery_source'], source['references'], n)
        metadata['HIGH'] = interval(sum(source.get(k, 0) for k in source_strata if k.startswith('HIGH')),
                                    source['references'], n)
        metadata['listed_in_selected_xml'] = interval(source['named_in_selected_XML'], source['references'], n)
        joint = recurrence['role_recurrence']['by_date'][day]
        for role, count in before.items():
            assert joint['shared'][role] + joint['single_look'][role] == count
        chart = recurrence['archive_linkage_sensitivity'][day]['original_civil_chart_controls']['radii']['50']
        geometry = receipts['parent']['waveform_support'][day]
        exact_read = geometry['observed']['adaptive33']['explicit_nonship'] - withdrawn['explicit_nonship']
        side_results = receipts['direction']['additional']['directional_readings'][day]
        same_side = side_results['explicit_nonship']
        assert same_side['read'] == geometry['observed']['adaptive33']['explicit_nonship']
        same_side_ship = side_results['tp']
        assert same_side_ship['read'] == geometry['observed']['adaptive33']['tp'] and not withdrawn.get('tp')
        same_side_ship_higher += same_side_ship['matched_gt_crossed']
        same_side_ship_read += same_side_ship['read']
        details[day] = {
            'current_roles': after,
            'current_distinct_nearest_nonship_references': n,
            'source_bounds': metadata,
            'stable_explicit_nonship_across_120_to_280m_on_parent': interval(
                link['invariant_roles_all_radii']['explicit_nonship'], b, n),
            'common_two_date_search_support_nonship': interval(joint['shared']['explicit_nonship'], b, n),
            'fixed_chart_nonship_alarm_and_nearest_reference_within_50m': interval(
                chart['explicit_nonship_with_both_alarm_and_nearest_original_ref_near_site'], b, n),
            'nonship_near_fixed_chart_with_supported_50m_disk': interval(
                chart['roles_on_supported_disk']['explicit_nonship'], b, n),
            'unmatched_farther_than_800m_from_any_same_day_known_reference': interval(
                link['nearest_known_event']['over_800_m']['unmatched'], before['unmatched'], after['unmatched']),
            'physical_vh_33_ranges_any_8_to_128_pulses': exact_read,
            'physical_vh_33_ranges_with_128_pulses': interval(geometry['observed']['width128_33']['explicit_nonship'], b, n),
            'strict_same_side_spectral_overlap_better_than_swapped_among_read': interval(
                same_side['matched_gt_crossed'], same_side['read'], exact_read),
        }
    n = point['breakdown']['explicit_nonship']
    dupe = point['breakdown']['duplicate']
    assert point['fp'] == n + point['breakdown']['unmatched'] + dupe
    assert n == sum(row['current_roles']['explicit_nonship'] for row in details.values())
    assert abs(sum(v['effective_area_km2'] for v in receipts['source'].values()) - 3207.8956) < 1e-7
    pairs = recurrence['role_recurrence']['clear_reference_pairs']['50']
    stronger = pairs['refs_also_mutually_unique_within_50m']
    weaker = pairs['mutually_unique_alarm_pairs']
    assert weaker == pairs['both_unique_same_date_refs'] and stronger == pairs['both_refs_in_shared_support']
    parts = ('human_discovery', 'HIGH', 'HIGH__ais/manual', 'listed_in_selected_xml')
    source_summary = {k: [sum(row['source_bounds'][k][i] for row in details.values()) for i in (0, 1)] for k in parts}
    fields = (
        'stable_explicit_nonship_across_120_to_280m_on_parent', 'common_two_date_search_support_nonship',
        'fixed_chart_nonship_alarm_and_nearest_reference_within_50m',
        'nonship_near_fixed_chart_with_supported_50m_disk',
        'unmatched_farther_than_800m_from_any_same_day_known_reference',
        'physical_vh_33_ranges_with_128_pulses', 'strict_same_side_spectral_overlap_better_than_swapped_among_read',
    )
    result = {k: [sum(row[k][i] for row in details.values()) for i in (0, 1)] for k in fields}
    slopes = receipts['slope']['final']
    slope_totals = {k: [slopes[k]['point'][v] for v in ('tp', 'fp')] for k in ('sloped', 'reflected_slope', 'flat', 'quarter_prf')}
    assert slope_totals['sloped'] == slope_totals['reflected_slope']
    return dict(input_aggregate_sha256=digests, current=point, by_day=details, source_bounds=source_summary,
                marginal_bounds=result, observed_nonship_33_ranges_any_8_to_128_pulses=sum(
                    row['physical_vh_33_ranges_any_8_to_128_pulses'] for row in details.values()),
                strict_same_side_spectral_overlap_better_than_swapped_among_ship_reads={
                    'same_side_higher': same_side_ship_higher, 'ship_reads': same_side_ship_read},
                both_alert_ends_retained_ground_recurrence_50m_pairs=[weaker - removed, weaker],
                both_alert_ends_retained_ground_and_reference_recurrence_50m_pairs=[stronger - removed, stronger],
                physical_mechanism_classes_confirmed_independently=0,
                true_slope_and_mismatch_control_parent_points=slope_totals, area_extra_alarm_budget=3,
                minimum_remaining_extras_waiving_all_unassociated=n + dupe,
                minimum_explicit_nonship_removal_if_duplicate_unchanged=n + dupe - 3,
                optimistic_precision_if_all_unassociated_are_distinct_true_ships=(point['tp'] + point['breakdown']['unmatched']) / (point['tp'] + point['fp']),
                formal_confirmation_scored=False, new_science_bytes_read=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE.parent)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    target = HERE / 'receipt.json'
    text = json.dumps(summarize(args.root), ensure_ascii=False, indent=2) + '\n'
    if args.verify:
        assert target.read_text(encoding='utf-8') == text
    else:
        target.write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
