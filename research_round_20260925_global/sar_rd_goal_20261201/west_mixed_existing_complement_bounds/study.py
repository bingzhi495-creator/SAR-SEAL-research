"""Bound the unsupported short-window subset from the existing public West marginals."""

from hashlib import sha256
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ('20200824', '20200910')
ROLES = ('tp', 'explicit_nonship', 'unmatched', 'duplicate', 'ignored')
EXTRAS = ('explicit_nonship', 'unmatched', 'duplicate')
SHORT = 'west_mixed_32x17_spectral/waveform_support.json'
GRD = 'west_mixed_exact_cross_track_replay/results.json'
BUDGET = 'west_mixed_exact_cross_track_replay/read_budget.json'
OLD = 'west_mixed_exact_cross_track_replay/baseline.json'


def read(key, receipts):
    raw = (PUBLIC / key).read_bytes()
    receipts[key] = dict(bytes=len(raw), sha256=sha256(raw).hexdigest())
    return json.loads(raw)


def intersect(a, b, total):
    assert 0 <= min(a, b) <= max(a, b) <= total
    return [max(0, a + b - total), min(a, b)]


def totals(per_role, keys):
    return [sum(per_role[role][side] for role in keys) for side in range(2)]


def complement(short, grd):
    days = {}
    for day in DAYS:
        role_source = short['by_day'][day]
        population = role_source['population']
        roles = role_source['by_scope']['all']
        absent, present = roles['neither'], roles['all_32']
        assert all(absent[key] + present[key] == population[key] for key in ROLES)
        cross = grd['by_day'][day]
        outside = cross['outside_common_support']
        counts = {key: intersect(absent[key], cross['common_support'][key], population[key])
                  for key in ROLES}
        assert all(cross['common_support'][key] + outside[key] == population[key] for key in ROLES)
        # Each gate is a subset of five-look common support. A narrower scene must keep it that way.
        arms = {}
        for name, raw in cross['arms'].items():
            arms[name] = {}
            for kind, original in raw.items():
                assert all(original[key] <= cross['common_support'][key] for key in ROLES)
                areas = {key: intersect(absent[key], original[key], population[key]) for key in ROLES}
                arms[name][kind] = dict(roles=areas, billed=totals(areas, EXTRAS))
        days[day] = dict(unsupported_short=absent, joint_available_ranges=counts,
                         supported_unmatched_and_known_billed_range=totals(counts, EXTRAS), gate_ranges=arms)
    first, second = (days[d] for d in DAYS)
    quoted = {}
    for name, kinds in first['gate_ranges'].items():
        quoted[name] = {}
        for kind, a in kinds.items():
            b = second['gate_ranges'][name][kind]
            quoted[name][kind] = dict(roles={key: [a['roles'][key][idx] + b['roles'][key][idx] for idx in range(2)]
                                             for key in ROLES},
                                      billed=[a['billed'][idx] + b['billed'][idx] for idx in range(2)])
    return days, quoted


def budget(receipt, old):
    prior = receipt['inherited_public_coherence_bytes']
    by_group = {}
    for entry in receipt['reader_plans_and_receipts']:
        reads = entry['reads']
        by_group[entry['view']] = {name: sum(x[name] for x in reads) for name in
                                    ('network_bytes', 'metadata_network_bytes', 'network_tiles', 'local_tiles')}
    spend = {name: sum(x[name] for x in by_group.values()) for name in
             ('network_bytes', 'metadata_network_bytes', 'network_tiles', 'local_tiles')}
    assert prior + spend['network_bytes'] == receipt['accounted_public_bytes']
    profile_counts = {d: old['phases']['historical']['by_day'][d]['old_scope']['reused_profiles'] for d in DAYS}
    assert profile_counts == {d: 0 for d in DAYS}
    return dict(full_read_bytes=receipt['accounted_public_bytes'], inherited_coherence_bytes=prior,
                full_grd_metadata_bytes=spend['metadata_network_bytes'],
                full_grd_tile_bytes=spend['network_bytes']-spend['metadata_network_bytes'],
                full_grd_network_tiles=spend['network_tiles'], full_grd_local_tiles=spend['local_tiles'],
                historical_profiles_reused=profile_counts, prior_cache_written=receipt['caches_written'],
                group_reads=by_group, reduced_scientific_bytes_requires_new_exact_range_preflight=True)


def study():
    receipts = {}
    short, grd, io, old = (read(key, receipts) for key in (SHORT, GRD, BUDGET, OLD))
    assert (grd['baseline']['tp'], grd['baseline']['fp']) == (133, 207)
    dates, gate_bounds = complement(short, grd)
    roles = {role: [sum(dates[d]['joint_available_ranges'][role][end] for d in DAYS) for end in range(2)]
             for role in ROLES}
    return dict(receipts=receipts, baseline=grd['baseline'], by_day=dates,
                total_unsupported_short=sum(sum(d['unsupported_short'].values()) for d in dates.values()),
                total_unsupported_short_with_five_looks=totals(roles, ROLES),
                supported_billed=totals(roles, EXTRAS), eligible_roles=roles,
                total_gate_bounds=gate_bounds, prior_budget=budget(io, old),
                marginal_bounds_only=True, candidate_matches_recomputed=False,
                complement_needs_exact_candidate_membership=True, tiles_read_by_this_audit=0,
                formal_scored_km2=0)


if __name__ == '__main__':
    (HERE / 'bounds.json').write_text(json.dumps(study(), sort_keys=True, indent=2) + '\n', encoding='utf8')
