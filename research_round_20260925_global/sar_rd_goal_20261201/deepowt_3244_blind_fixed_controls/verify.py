"""Check the frozen public blind experiment receipts without accessing external data."""
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(filename):
    return json.loads((HERE/filename).read_bytes())


def file_sha(filename):
    return sha256((HERE/filename).read_bytes()).hexdigest()


def verify():
    plan = read('prelock.json')
    assert plan['protocol_sha256']==file_sha('PROTOCOL_ZH.md')
    assert plan['source_sha256']==file_sha('scan.py')
    assert plan['labels_read']==plan['echo_bytes']==0
    assert {int(g) for g in plan['geometry']}=={11,14}
    groups = plan['geometry']
    assert sum(g['supported_cells'] for g in groups.values())-plan['overlap_cells']==plan['common_union_cells']
    assert plan['common_union_km2']==plan['common_union_cells']*.0625
    for g in groups.values():
        assert g['physically_supported_before_budget']==g['supported_cells']+g['omitted_cells_due_to_budget']
        assert 0 < g['object_bytes'] <= 32 << 20
        assert g['supported_cells']==sum(g['windows'].values())
    blind = read('blind.json')
    assert blind['prelock_sha256']==file_sha('prelock.json')
    assert blind['expert_labels_read']==0 and not blind['individual_locations_saved']
    assert blind['ocean_km2']==plan['common_union_km2']
    assert blind['ground_cells']==plan['common_union_cells']
    object_urls = set()
    for key, row in blind['read'].items():
        assert row['bytes']==sum(x['bytes'] for x in row['objects'])==groups[key]['object_bytes']
        assert len(row['objects'])==groups[key]['object_count']
        for item in row['objects']:
            assert item['url'] not in object_urls and '?' not in item['url']
            assert item['status']==200 and len(item['sha256'])==64
            object_urls.add(item['url'])
        assert sum(x['ground_cells'] for x in row['windows'].values())==groups[key]['supported_cells']
        assert all(max(x['correlation_error'],x['parseval_error'])<1e-6 for x in row['windows'].values())
    assoc = read('association.json')
    assert assoc['blind_sha256']==file_sha('blind.json')
    assert not assoc['whole_ocean_truth'] and not assoc['application_score']
    assert 0<=assoc['publisher_test_in_complete_grid']<=assoc['refs_in_complete_grid']<=assoc['candidate_expert_turbines']
    for name, details in assoc['arms'].items():
        total = blind['blind_arms'][name]['final_blind_alerts']
        for field,matches in details.items():
            assert matches['alerts']==total
            assert all(row['matched']<=min(matches['eligible'],total) for row in matches['radii_m'].values())
            count = [matches['radii_m'][str(r)]['matched'] for r in (120,200,240)]
            assert count==sorted(count)
            if not field.startswith('publisher_test'):
                assert all(row['alerts_unassociated']==total-row['matched'] for row in matches['radii_m'].values())
    return dict(protocol_sha256=file_sha('PROTOCOL_ZH.md'),prelock_sha256=file_sha('prelock.json'),
                blind_sha256=file_sha('blind.json'),association_sha256=file_sha('association.json'),
                unique_echo_objects=len(object_urls),raw_echo_bytes=sum(g['bytes'] for g in blind['read'].values()),
                ground_cells=blind['ground_cells'],ocean_km2=blind['ocean_km2'])


if __name__=='__main__':
    print(json.dumps(verify(),indent=2,sort_keys=True))
