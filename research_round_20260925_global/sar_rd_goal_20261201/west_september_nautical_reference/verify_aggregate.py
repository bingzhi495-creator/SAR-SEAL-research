"""Independently reconcile ordinary output and published baselines without candidate data."""

from hashlib import sha256
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
RESULT = HERE / 'results.json'
BASELINE = HERE.parent / 'west_coherence_support_release/results.json'


def verify():
    result = json.loads(RESULT.read_bytes())
    baseline = json.loads(BASELINE.read_bytes())['points']['released_true']
    assert result['baseline'] == baseline
    expected = {'tp': 97, 'explicit_nonship': 5, 'unmatched': 156, 'duplicate': 0, 'ignored': 6}
    assert result['cohort'] == expected
    assert all(result[k] == 0 for k in ('newly_confirmed_identities', 'new_radar_waveform_bytes', 'formal_scored_area_km2'))
    for zone in result['chart_zones'].values():
        arms = zone['per_arm']
        for arm in arms.values():
            assert sum(arm['roles'].values()) <= arm['observed_cells'] <= zone['nominal_geometric_cells']
            assert all(n <= expected[r] for r, n in arm['roles'].items())
        for direction, pair in zone['paired_common_support'].items():
            cap = [arms[name]['observed_cells'] for name in ('native', direction)]
            assert 0 <= pair['cells'] <= min(cap)
            for bound, side in (('native', 'native'), (direction, 'shifted')):
                assert sum(pair[side].values()) <= pair['cells']
                assert all(n <= arms[bound]['roles'][r] for r, n in pair[side].items())
        shared = zone['five_arm_shared']
        assert all(shared['cells'] <= pair['cells'] for pair in zone['paired_common_support'].values())
        for arm, shares in shared['roles'].items():
            assert sum(shares.values()) <= shared['cells']
            assert all(n <= arms[arm]['roles'][r] for r, n in shares.items())
    dated = result['dated_imo_incident']
    assert not dated['passed_time_requirement'] and dated['incident_lead_seconds'] == 172804.918
    assert dated['inside_nominal_cmr'] and sum(dated['nearby_alarm_roles'].values()) <= dated['valid_200m_cells']
    source = result['official_source_receipts']['official_media']
    media = json.loads((HERE / 'media_verification.json').read_bytes())
    assert source['sha256'] == media['2020']['sha256']
    assert media['2019']['title_ship_schedule_or_log'] == 17
    assert media['2020']['title_ship_schedule_or_log'] == 0
    return dict(aggregate_arithmetic_verified=True, measured_sha256=sha256(RESULT.read_bytes()).hexdigest(),
                checked_chart_zones=len(result['chart_zones']), original_point_matches=True,
                independently_retrieved_media_control=True, candidate_data_opened_to_verify=False)


if __name__ == '__main__':
    (HERE / 'verification.json').write_text(json.dumps(verify(), indent=2, sort_keys=True) + '\n', encoding='utf8')
