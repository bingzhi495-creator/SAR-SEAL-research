"""Offline consistency checks for the published E642 aggregate extension."""
import json
from pathlib import Path


result = json.loads(Path(__file__).with_name('receipt.json').read_text(encoding='utf-8'))
groups = result['plans']
assert result['status'] == 'measured'
assert result['priority_scope'] == 22
assert [g['geometry_selected'] for g in groups] == [9, 8, 3, 1, 1]
assert sum(g['echo_blocks'] for g in groups[2:]) == 14
for key, plan_set in (('ordinary_cache_bytes', groups[:2]), ('public_response_bytes', groups[2:])):
    assert result['reads']['echo_' + key] == sum(p['echo_bytes'] for p in plan_set)
for source in ('original_reproduced', 'extension', 'all_prioritized'):
    sample = result[source]
    count = sum(sample['signed_opposite_center_positivity'].values())
    assert sample['same_support_windows'] == count
    pairing = sample['signed_opposite_center_positivity']
    by_arm = sample['local_contrast']
    assert by_arm['signed']['center']['above'] == pairing.get('both_positive', 0) + pairing.get('signed_only', 0)
    assert by_arm['opposite']['center']['above'] == pairing.get('both_positive', 0) + pairing.get('opposite_only', 0)
    assert all(arm['center']['n'] == arm['central_3x3_max']['n'] == count for arm in by_arm.values())
for arm in result['all_prioritized']['local_contrast']:
    for statistic in ('center', 'central_3x3_max'):
        sections = result['original_reproduced'], result['extension']
        total = sum(section['local_contrast'][arm][statistic]['above'] for section in sections)
        assert total == result['all_prioritized']['local_contrast'][arm][statistic]['above']
assert result['new_formal_full_sea_area_km2'] == 0
assert result['confirmed_nonship_scattering_points'] is None
print('E642 locked geometry, byte arithmetic and paired measurement aggregates agree')
