"""Verify the public Piraeus pairing and local AIS aggregate without network traffic."""

from argparse import ArgumentParser
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path):
    data = path.read_bytes()
    return json.loads(data), sha256(data).hexdigest()


def dt(s):
    return datetime.fromisoformat(s.replace('Z', '+00:00'))


def overlap(burst_window, raw_window):
    a, b = map(dt, burst_window)
    c, d = map(dt, raw_window)
    return round(max(0, (min(b, d) - max(a, c)).total_seconds()), 6)


def verify(require_ais=False):
    catalog, catalog_sha = load(HERE / 'catalogue.json')
    paths = {'catalogue.json': catalog_sha}
    assert catalog['formal_scored_area_km2'] == 0
    counts = {}
    selected = []
    for day, expect in (('2019-12-03', 4), ('2019-12-09', 2)):
        case = catalog['cases'][day]
        assert case['hits'] == 2 * expect
        assert case['distinct_physical_burst_count'] == len(case['bursts']) == expect
        assert case['raw'][case['selected_raw']]['covers_port_box']
        for name, burst in case['bursts'].items():
            assert set(burst['polarization_concept_ids']) == {'VH', 'VV'}
            assert 0 < burst['intersection_port_raw_burst_km2'] <= catalog['port_bbox_km2_approx']
            for label, raw in [('old', case['old_raw']), ('selected', case['selected_raw'])]:
                assert burst[f'overlap_with_{label}_raw_seconds'] == overlap(burst['utc'], case['raw'][raw]['utc'])
            duration = (dt(burst['utc'][1]) - dt(burst['utc'][0])).total_seconds()
            assert burst['overlap_with_selected_raw_seconds'] == duration
            tag = burst['polarization_concept_ids']['VH']
            counts[tag] = (day, burst)
            if name == case['selected_burst']:
                selected.append(tag)
    adjacent = catalog['cases']['2019-12-03']['raw']['G1663776793-ASF']['anonymous_probe']
    probe = (adjacent['asf_catalogue_link'], adjacent['asf_public_delivery'],
             adjacent['cdse']['anonymous_archive_access'])
    assert [arm['status'] for arm in probe] == [307, 302, 401]
    assert sum(arm['scientific_bytes'] for arm in probe) == 0
    assert probe[1]['redirect_host'] == 'urs.earthdata.nasa.gov'
    result = {'catalogue_checks_passed': True, 'source_sha256': paths,
              'formal_scored_area_km2': 0, 'main_vh_ids': selected, 'ais_checks_passed': False}
    ais_path = HERE / 'local_ais.json'
    if not ais_path.exists():
        assert not require_ais
        return result

    ais, ais_sha = load(ais_path)
    old, prior_sha = load(HERE.parent / 'harbor_piraeus_brest_actual_ais_admission' / 'actual_ais.json')
    paths.update({'local_ais.json': ais_sha, 'previous_actual_ais.json': prior_sha})
    static_fields = ('checked_crc', 'complete_member', 'compressed_ais_science_bytes', 'decoded_csv_bytes',
                     'decoded_rows', 'nonmonotonic_rows', 'received_ais_bytes', 'received_ais_sha256',
                     'request_count', 'official_zip', 'filename')
    assert all(ais[f] == old[f] for f in static_fields)
    assert 0 < ais['received_ais_bytes'] <= 160 * 1024**2
    assert ais['checked_crc'] and ais['complete_member'] and not ais['individual_positions_saved']
    assert ais['formal_scored_area_km2'] == 0
    assert set(ais['scenes']) == set(counts) == set(ais['local_windows'])
    for key, row in ais['scenes'].items():
        day, burst = counts[key]
        start, end = map(dt, burst['utc'])
        assert dt(row['start_utc']) == start and dt(row['stop_utc']) == end
        local = ais['local_windows'][key]
        assert abs((dt(local['mid_utc']) - (start + (end - start) / 2)).total_seconds()) <= 0.000001
        assert local['day'] == day and local['selected_main'] == (key in selected)
        assert local['paired_raw'] == catalog['cases'][day]['selected_raw']
        assert 0 <= row['distinct_during'] <= row['reports_during'] <= row['reports_60']
        assert 0 <= row['distinct_both_sides_30_s'] <= row['distinct_both_sides_60_s'] <= row['distinct_in_60_s']
        assert row['distinct_during'] <= row['distinct_in_60_s'] <= row['reports_60']
    result['ais_checks_passed'] = True
    return result


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--require-ais', action='store_true')
    args = parser.parse_args()
    receipt = verify(args.require_ais)
    (HERE / 'verification.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n', encoding='utf-8')
