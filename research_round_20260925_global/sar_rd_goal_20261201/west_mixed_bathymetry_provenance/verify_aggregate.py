"""Independently verify the ordinary provenance receipt without reading candidates."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
EXPECTED = {
    '20200824': {'tp': 36, 'explicit_nonship': 24, 'unmatched': 21, 'duplicate': 1, 'ignored': 13},
    '20200910': {'tp': 97, 'explicit_nonship': 5, 'unmatched': 156, 'duplicate': 0, 'ignored': 6},
}


def read(path):
    return json.loads(path.read_bytes())


def run():
    measured = HERE / 'results.json'
    result = read(measured)
    previous = read(HERE.parent / 'west_mixed_bathymetry_recheck/results.json')['by_day']
    assert set(result['by_day']) == set(EXPECTED)
    assert result['new_sar_vh_bytes'] == result['training_updates'] == result['formal_scored_area_km2'] == 0
    all_roles = Counter()
    etopo_bytes = 0
    for day, counts in EXPECTED.items():
        frame = result['by_day'][day]
        assert frame['n'] == sum(counts.values())
        assert 0 < frame['unique_cells'] <= frame['n']
        etopo = frame['etopo_receipt']['body_bytes']
        assert 0 < etopo <= 2 * 1024**2
        etopo_bytes += etopo
        original = previous[day]['outside_facility_by_role']
        original_shallow = previous[day]['layers']['outside_facility_native']['native']
        for key, value in counts.items():
            for domain, n in (('all', value), ('outside_facility', original.get(key, 0))):
                table = frame['roles'][domain][key]
                assert table['n'] == n
                assert 0 <= table['unique_cells'] <= min(n, frame['unique_cells'])
                assert all(sum(table[field].values()) == n for field in
                           ('tid_codes', 'source_classes', 'gebco_bands', 'etopo_bands', 'alignment'))
                assert sum(table['etopo_shallow_source_classes'].values()) == table['etopo_bands'].get('shallow', 0)
                assert (table['alignment'].get('both_shallow', 0) + table['alignment'].get('etopo_only_shallow', 0)
                        <= table['etopo_bands'].get('shallow', 0))
                if domain == 'outside_facility':
                    assert table['etopo_bands'].get('shallow', 0) == original_shallow[key].get('1', 0)
        all_roles.update(counts)
    assert result['baseline']['tp'] == all_roles['tp'] == 133
    assert sum(all_roles[r] for r in ('explicit_nonship', 'unmatched', 'duplicate')) == result['baseline']['fp'] == 207
    assert result['baseline']['breakdown'] == dict(all_roles)
    gebco = result['gebco']
    counts = [frame['unique_cells'] for frame in result['by_day'].values()]
    assert max(counts) <= gebco['requests'] <= sum(counts) <= 359
    assert 0 < gebco['response_bytes'] <= 4096 * gebco['requests']
    assert result['protocol_sha256'] == sha256((HERE / 'PROTOCOL_ZH.md').read_bytes()).hexdigest()
    return dict(aggregate_arithmetic_verified=True, sha256=sha256(measured.read_bytes()).hexdigest(),
                total_roles=dict(all_roles), site_baseline_verified=True, etopo_prior_stratum_verified=True,
                gebco_requests=gebco['requests'], gebco_body_bytes=gebco['response_bytes'],
                etopo_body_bytes=etopo_bytes, input_candidates_opened=False, independent_data_retrieval=False)


if __name__ == '__main__':
    (HERE / 'verification.json').write_text(json.dumps(run(), indent=2, sort_keys=True) + '\n', encoding='utf8')
