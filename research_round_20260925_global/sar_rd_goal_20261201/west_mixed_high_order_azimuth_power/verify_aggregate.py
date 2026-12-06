"""Verify the archived aggregate of the West same-pass VH parent-point study."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE_NAME = '../west_mixed_exact_cross_track_replay/baseline.json'
DAYS = ('20200824', '20200910')
ARMS = ('first', 'second', 'third', 'high', 'first_and_high')
AXES = ('true', 'rotation')
EXTRA = ('explicit_nonship', 'unmatched', 'duplicate')
ROLES = ('tp', *EXTRA, 'ignored')
ZONES = ('all', 'outside_facility_50m', 'inside_facility_50m')
CELLS = ('both_hit', 'true_only', 'rotation_only', 'neither_hit')
CONTRAST = ('true_above_by_3db', 'rotation_above_by_3db', 'difference_within_3db')
COUNTS = ('population', 'paired', *CELLS, *CONTRAST)


def check(passed, name):
    if not passed:
        raise ValueError(name)


def nonnegative(value, name):
    check(type(value) is int and value >= 0, f'{name}: expected nonnegative integer')
    return value


def role_counts(data, name):
    check(set(data) <= set(ROLES), f'{name}: roles')
    return Counter({r: nonnegative(data.get(r, 0), f'{name}/{r}') for r in ROLES})


def check_table(tables, population, anchors, name):
    check(set(tables) == set(ZONES), f'{name}: facility strata')
    for zone in ZONES:
        tab = tables[zone]
        check(set(tab) == {'all', *ROLES}, f'{name}/{zone}: role strata')
        for role, row in tab.items():
            place = f'{name}/{zone}/{role}'
            count = {k: nonnegative(row[k], f'{place}/{k}') for k in COUNTS}
            check(count['paired'] <= count['population'], f'{place}: common support')
            check(sum(count[k] for k in CELLS) == count['paired'], f'{place}: four cells')
            check(sum(count[k] for k in CONTRAST) == count['paired'], f'{place}: directional contrast cells')
            median = row['median_true_minus_rotation_db']
            check((count['paired'] > 0 and isinstance(median, (int, float)) and isfinite(median)) or
                  (count['paired'] == 0 and median is None), f'{place}: supported median')
        check(all(tab['all'][k] == sum(tab[r][k] for r in ROLES) for k in COUNTS),
              f'{name}/{zone}: role strata do not sum')
    for role in ('all', *ROLES):
        row = tables['all'][role]
        check(all(row[k] == sum(tables[z][role][k] for z in ZONES[1:]) for k in COUNTS),
              f'{name}/{role}: facility strata do not sum')
    for role in ROLES:
        row = tables['all'][role]
        check(row['population'] == population[role] and row['paired'] <= anchors[role],
              f'{name}/{role}: original population or centre support')
    return tables['all']


def identities(rematched, old, now, name):
    check(set(rematched) == set(DAYS), f'{name}: identity dates')
    summary = Counter()
    for day in DAYS:
        keys = rematched[day]
        lost, gained = (nonnegative(keys[k], f'{name}/{day}/{k}') for k in ('lost', 'gained'))
        check(set(keys) == {'lost', 'gained'} and lost <= old[day]['tp'] and gained <= now[day]['tp']
              and now[day]['tp'] == old[day]['tp'] - lost + gained, f'{name}/{day}: true-ship identity delta')
        summary.update(keys)
    return dict(summary)


def point(summary, cut, references, area, name):
    check(set(summary['days']) == set(DAYS), f'{name}: dates')
    per_day = {d: role_counts(v, f'{name}/{d}') for d, v in summary['days'].items()}
    roles = sum(per_day.values(), Counter())
    true = roles['tp']
    fp = sum(roles[r] for r in EXTRA)
    check(roles == role_counts(summary['breakdown'], f'{name}/pooled'), f'{name}: pooled counts')
    check((summary['tp'], summary['fp'], summary['threshold']) == (true, fp, cut), f'{name}: exact threshold and point')
    precision = summary['precision']
    check(isclose(precision, true / (true + fp)) if true + fp else precision is None, f'{name}: precision')
    check(isclose(summary['recall'], true/references) and true <= references, f'{name}: recall')
    check(isclose(summary['extra_per_1000_km2'], 1000*fp/area), f'{name}: rate')
    accepted = 5*true >= 4*references and true >= 9*fp and 1000*fp <= area
    check(summary['accepted'] is accepted, f'{name}: gates')
    return per_day, {'tp': true, 'fp': fp, 'accepted': accepted}


def verify_audit(baseline, audit, name='DN'):
    check(audit['baseline'] == baseline['baseline'], f'{name}: exact baseline changed')
    check(audit['formal_confirmation_scored'] is False and audit['historical_only'] is True
          and audit['newly_fitted_parameters'] == 0 and audit['new_thresholds_selected'] is False,
          f'{name}: historical diagnostics only')
    check(audit['peak_above_center_db'] == 10 and audit['directional_difference_db'] == 3
          and audit['minimum_common_samples_per_sign'] == 16, f'{name}: preregistered rules')
    check(set(audit['by_day']) == set(DAYS) and set(audit['rematched']) == set(ARMS), f'{name}: scope')
    cut, references, area = (baseline[k] for k in ('locked_cut', 'reference_ships', 'area_km2'))
    old, _ = point(baseline['baseline'], cut, references, area, f'{name}/baseline')
    report = {arm: {'by_day': {}, 'arms': {}} for arm in ARMS}
    for day in DAYS:
        row = audit['by_day'][day]
        anchors = role_counts(row['measured_anchor_by_role'], f'{name}/{day}/anchor')
        check(set(row['arms']) == set(ARMS) and all(anchors[k] <= old[day][k] for k in ROLES), f'{name}/{day}: anchor')
        for arm, branch in row['arms'].items():
            context = f'{name}/{day}/{arm}'
            all_roles = check_table(branch['paired_counts'], old[day], anchors, context)
            outside = role_counts(branch['outside_common_support_by_role'], context)
            check(all(outside[k] + all_roles[k]['paired'] == old[day][k] for k in ROLES), f'{context}: support partition')
            check(branch['unreached_billed_lower_bound'] == outside['explicit_nonship'] + outside['unmatched'],
                  f'{context}: fixed-absence lower bound')
            report[arm]['by_day'][day] = all_roles
        for union, members in (('high', ('second', 'third')), ('first_and_high', ('first', 'high'))):
            for role in ('all', *ROLES):
                merged = report[union]['by_day'][day][role]
                for column in ('paired', *AXES):
                    def value(arm):
                        raw = report[arm]['by_day'][day][role]
                        return raw['paired'] if column == 'paired' else raw['both_hit'] + raw[column + '_only']
                    check(max(map(value, members)) <= value(union) <= sum(map(value, members)),
                          f'{name}/{day}/{union}/{role}/{column}: disjunction bounds')
    for arm, branches in audit['rematched'].items():
        check(set(branches) == set(AXES), f'{name}/{arm}: axes')
        for axis, branch in branches.items():
            scope = f'{name}/{arm}/{axis}'
            after, scores = point(branch['point'], cut, references, area, scope)
            changes = identities(branch['true_ship_identities'], old, after, scope)
            hard_by_day = {}
            for day in DAYS:
                strata = report[arm]['by_day'][day]
                dropped = Counter({r: strata[r]['both_hit'] + strata[r][axis + '_only'] for r in ROLES})
                check(sum(dropped.values()) + sum(after[day].values()) == sum(old[day].values()), f'{scope}/{day}: removed')
                for role in ('explicit_nonship', 'unmatched', 'ignored'):
                    check(after[day][role] + dropped[role] == old[day][role], f'{scope}/{day}/{role}: stable role')
                check(sum(a['tp'] + a['duplicate'] for a in (after[day], dropped))
                      == old[day]['tp'] + old[day]['duplicate'], f'{scope}/{day}: adjacent-role pool')
                hard_by_day[day] = dict(dropped)
            report[arm]['arms'][axis] = {**scores, **changes, 'hard_dropped_by_day': hard_by_day}
    return report


def verify_intersection(raw, common_dn, common_lut):
    check(set(raw) == set(common_dn) == set(common_lut), 'DN/lookup comparison arms')
    result = {}
    for arm in ARMS:
        result[arm] = {}
        for day in DAYS:
            full = raw[arm]['by_day'][day]
            dn = common_dn[arm]['by_day'][day]
            lut = common_lut[arm]['by_day'][day]
            for role in ('all', *ROLES):
                check(dn[role]['population'] == lut[role]['population'] == full[role]['population']
                      and dn[role]['paired'] == lut[role]['paired'] <= full[role]['paired'],
                      f'{arm}/{day}/{role}: identical support in DN and LUT')
                check(dn[role]['both_hit'] <= full[role]['both_hit'] and
                      all(dn[role]['both_hit'] + dn[role][axis + '_only']
                          <= full[role]['both_hit'] + full[role][axis + '_only'] for axis in AXES),
                      f'{arm}/{day}/{role}: DN hits cannot increase on reduced sample support')
            paired = dn['all']['paired']
            result[arm][day] = dict(paired=paired, dn={k: dn['all'][k] for k in CELLS},
                                    lut={k: lut['all'][k] for k in CELLS},
                                    both_axes_delta_counts={axis: (lut['all']['both_hit'] + lut['all'][axis + '_only'])
                                        - (dn['all']['both_hit'] + dn['all'][axis + '_only']) for axis in AXES})
    return result


def verify_budget(plan_receipt, baseline, raw=None):
    base_bytes = baseline['coherence_public_bytes']
    max_bytes = 550*1024**2
    standard_bytes = 350*1024**2
    check(plan_receipt['default_limit_bytes'] == standard_bytes and plan_receipt['replay_coherence_bytes'] == base_bytes,
          'DN: registered budget and baseline intake')
    check(plan_receipt['formal_confirmation_scored'] is False and plan_receipt['caches_written'] is False
          and plan_receipt['entire_candidate_queue'] is True and set(plan_receipt['plans']) == set(DAYS),
          'DN: receipt scope')
    projected = base_bytes
    day_products = {}
    for day, plan in plan_receipt['plans'].items():
        asset, = plan['assets']
        day_products[day] = asset['product']
        check(asset['date'] == day and asset['flight_direction'] == 'DESCENDING' and str(asset['measurement']).endswith('/iw-vh.tiff'),
              f'{day}: same date VH product')
        planned = plan['metadata_network_bytes'] + plan['expected_range_bytes']
        check(planned == plan['exact_network_upper_bytes'] and plan['expected_range_bytes'] == asset['missing_declared_bytes'],
              f'{day}: plan byte sum')
        check(asset['required_tiles'] == sum(asset[k] for k in ('missing_tiles', 'empty_declared_tiles', 'local_tiles')),
              f'{day}: planned tile classes')
        expected = baseline['by_day'][day]['unique_alerts']*(1 + 3*2*2*13**2)
        check(plan['total_points'] == expected and plan['union_geometric_points'] == asset['geometric_points'] <= expected,
              f'{day}: complete centre and window geometry')
        projected += planned
    profile = standard_bytes if projected <= standard_bytes else max_bytes
    check(plan_receipt['effective_limit_bytes'] == profile and plan_receipt['upper_including_replay_coherence_bytes'] == projected,
          'DN: effective budget and plan total')
    feasible = projected <= profile and all(x['fits'] is True for x in plan_receipt['plans'].values())
    result = dict(projected_upper_bytes=projected, limit_bytes=profile, replay_coherence_bytes=base_bytes)
    if raw is None:
        check(not feasible and plan_receipt['status'] == 'measured_intake_materially_exceeds_cap', 'DN: unexpected missing results')
        return result, day_products
    check(feasible and plan_receipt['status'] == 'planned' and set(raw['measured_receipts']) == set(DAYS), 'DN: executed plan')
    actual = base_bytes
    by_day = {}
    for day in DAYS:
        plan = plan_receipt['plans'][day]
        asset, = plan['assets']
        read, = raw['measured_receipts'][day]
        keys = ('date', 'relative_orbit', 'flight_direction', 'product', 'required_tiles', 'local_tiles',
                'empty_declared_tiles', 'missing_tiles', 'missing_declared_bytes', 'range_sha256', 'geometric_points')
        check(all(asset[k] == read[k] for k in keys), f'{day}: completed ranges differ from plan')
        check(read['metadata_network_bytes'] == plan['metadata_network_bytes'] and read['unrequested_missing_tiles'] == 0
              and read['network_tiles'] + read['network_failures'] == asset['missing_tiles'], f'{day}: acquired tile classes')
        check(read['requested_tile_bytes'] == asset['missing_declared_bytes']
              and read['metadata_network_bytes'] <= read['network_bytes'] <= plan['exact_network_upper_bytes'],
              f'{day}: measured response bytes')
        if not read['network_failures']:
            check(read['network_bytes'] == plan['exact_network_upper_bytes'], f'{day}: complete tile byte count')
        check(read['total_points'] == plan['total_points'] and read['finite_points'] == read['halo_finite_points']
              == read['added_finite_points'] <= read['geometric_points'] and read['overlap_finite_points'] == 0,
              f'{day}: measured geometry')
        actual += read['network_bytes']
        by_day[day] = {k: read[k] for k in ('finite_points', 'network_bytes', 'network_tiles', 'local_tiles', 'network_failures')}
    check(actual == raw['accounted_network_bytes_including_replay'] <= projected, 'DN: actual cumulative scientific response bytes')
    return {**result, 'measured_including_replay_bytes': actual, 'by_day': by_day}, day_products


def verify_sigma(baseline, parent, raw_audit, sigma, budget, products):
    check(sigma['formal_confirmation_scored'] is False, 'LUT: scores outside formal scope')
    state = sigma['status']
    allowed = ('complete', 'not_started_xml_budget', 'failed_calibration')
    check(state in allowed, 'LUT: unknown calibration state')
    limit = 15_000_000
    reserved = budget['limit_bytes'] - budget['projected_upper_bytes']
    if state != 'complete':
        if state == 'not_started_xml_budget':
            check(sigma['calibration_metadata_limit_bytes'] == limit and sigma['projected_remaining_bytes'] == reserved < limit,
                  'LUT: insufficient metadata allowance')
        else:
            check(reserved >= limit and bool(sigma['failure']) and bool(sigma['failure_type']), 'LUT: calibration blocked')
        return {'status': state}
    check(sigma['official_lut_support_matched'] is True and sigma['additional_measurement_tile_bytes'] == 0
          and sigma['calibration_metadata_limit_bytes'] == limit <= reserved and set(sigma['calibration_receipts']) == set(DAYS),
          'LUT: dedicated read scope or limit')
    total_xml = 0
    for day, entry in sigma['calibration_receipts'].items():
        check(entry['product'] == products[day] and entry['polarization'] == 'VH', f'{day}: exact LUT source')
        check(entry['thermal_noise_subtracted'] is not entry['ipf_thermal_noise_corrected'], f'{day}: noise processing choice')
        amounts = [nonnegative(entry[k+'_bytes'], f'{day}/{k}') for k in ('annotation', 'gain', 'noise')]
        check(all(k <= 2_500_000 for k in amounts) and all(k > 0 for k in amounts[:2])
              and (amounts[-1] > 0) is entry['thermal_noise_subtracted'], f'{day}: actual LUT read sizes')
        total_xml += sum(amounts)
        check(entry['finite_input'] == budget['by_day'][day]['finite_points']
              and 0 <= entry['finite_output'] <= entry['input_on_reader_grid'] <= entry['finite_input'], f'{day}: LUT support')
        for k in ('unsupported_gain','unsupported_noise','nonpositive_corrected_power'):
            check(0 <= entry[k] <= entry['input_on_reader_grid'] - entry['finite_output'], f'{day}/{k}: rejected subset')
        axes = [role_counts(sigma[key]['by_day'][day]['measured_anchor_by_role'], f'LUT/{day}/anchors')
                for key in ('common_dn', 'common_sigma_nought')]
        broad = role_counts(parent['by_day'][day]['measured_anchor_by_role'], f'DN/{day}/anchors')
        check(axes[0] == axes[1] and all(axes[0][role] <= broad[role] for role in ROLES), f'{day}: exact shared anchor roles')
    check(total_xml == sigma['calibration_network_bytes'] <= limit
          and budget['measured_including_replay_bytes'] + total_xml <= budget['limit_bytes'], 'LUT: combined read cost')
    first = verify_audit(baseline, sigma['common_dn'], 'common_dn')
    other = verify_audit(baseline, sigma['common_sigma_nought'], 'common_sigma_nought')
    return dict(status=state, calibrated_xml_bytes=total_xml, with_calibration_total_bytes=budget['measured_including_replay_bytes']+total_xml,
                intersection=verify_intersection(raw_audit, first, other),
                common_dn_hard_scores={a: first[a]['arms'] for a in ARMS},
                common_lut_hard_scores={a: other[a]['arms'] for a in ARMS})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=HERE, help='Ordinary directory after the main process stops')
    parser.add_argument('--baseline', type=Path, default=HERE / BASELINE_NAME)
    parser.add_argument('--write', type=Path, help='Separate verification JSON output')
    args = parser.parse_args()
    paths = {'baseline.json': args.baseline, 'preflight.json': args.input / 'preflight.json'}
    for name in ('results.json', 'sigma_results.json'):
        path = args.input / name
        if path.is_file():
            paths[name] = path
    if not all(path.is_file() for path in paths.values()):
        parser.exit(0, 'Verification pending: the completed ordinary preflight receipt is required.\n')
    bodies = {name: path.read_bytes() for name, path in paths.items()}
    source = {name: sha256(body).hexdigest() for name, body in bodies.items()}
    values = {name: json.loads(body) for name, body in bodies.items()}
    base = values['baseline.json']['phases']['historical']
    raw = values.get('results.json')
    budget, products = verify_budget(values['preflight.json'], base, raw)
    out = dict(source_sha256=source, budget=budget, formal_confirmation_scored=False)
    if raw is None:
        out['status'] = 'intake_over_cap_verified'
    else:
        dn = verify_audit(base, raw)
        out.update(status='dn_aggregate_verified', dn_hard_scores={a: dn[a]['arms'] for a in ARMS})
        if 'sigma_results.json' in values:
            out['dn_and_lut'] = verify_sigma(base, raw, dn, values['sigma_results.json'], budget, products)
            if out['dn_and_lut']['status'] == 'complete':
                out['status'] = 'dn_lut_aggregates_verified'
    text = json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if args.write:
        if args.write.resolve() in {p.resolve() for p in paths.values()}:
            parser.error('--write cannot overwrite an input receipt')
        args.write.write_text(text, encoding='utf-8', newline='\n')
    print(text, end='')


if __name__ == '__main__':
    main()
