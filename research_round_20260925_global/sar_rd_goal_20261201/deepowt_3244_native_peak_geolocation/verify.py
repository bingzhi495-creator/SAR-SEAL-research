"""Check the unchanged peak counts, geolocation digest and reference accounting offline."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLIND = HERE.parent/'deepowt_3244_blind_fixed_controls'


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    a,b=(read(HERE/f) for f in ('location_lock.json','result.json'))
    old=read(BLIND/'blind.json')
    assert a['source_blind_sha256']==sha(BLIND/'blind.json')
    assert a['source_prelock_sha256']==sha(BLIND/'prelock.json')
    assert a['finland_method_sha256']==sha(HERE.parent/'finland_native_peak_ground_inversion'/'study.py')
    assert a['study_code_sha256']==sha(HERE/'locate.py') and a['protocol_sha256']==sha(HERE/'PROTOCOL_ZH.md')
    assert b['location_lock_sha256']==sha(HERE/'location_lock.json')
    rights = HERE/'location_lock_pre_reference_repair.json'
    if rights.exists():
        earlier=read(rights)
        assert earlier['study_code_sha256']!=a['study_code_sha256']
        assert {k:v for k,v in earlier.items() if k!='study_code_sha256'}=={
            k:v for k,v in a.items() if k!='study_code_sha256'}
    assert a['reference_positions_read']==0 and not (a['positions_persisted'] or b['positions_persisted'])
    assert b['eligible_events']==7 and b['total_expert_events']==15
    assert not b['official_application_scoring'] and not b['target_identity_confirmed']
    for arm, record in a['methods'].items():
        assert record['locked_peak_count']==old['blind_arms'][arm]['final_blind_alerts']
        assert sum(record['proposal_cells_per_peak'].values())==record['locked_peak_count']
        assert len(record['location_sha256'])==64
        assert set(b['arms'][arm])==set(a['geo_modes'])
        for measurement in b['arms'][arm].values():
            pairs=[measurement['radii_m'][str(r)] for r in (120,200,240)]
            assert all(0<=r['pinned_pairs_inside']<=measurement['pinned_old_200m_pairs']<=7 for r in pairs)
            counts=[r['matched'] for r in pairs]
            assert counts==sorted(counts) and counts[-1]<=7
            assert measurement['shared_old_200m_pairs']<=min(counts[1],measurement['pinned_old_200m_pairs'])
    for method in ('original','same_frequency'):
        before=b['arms'][method]['old_center']
        after=b['arms'][method]['original_clock/+0_m_s']
        assert [before['radii_m'][str(r)]['matched'] for r in (120,200,240)]==[1,6,6]
        assert [after['radii_m'][str(r)]['matched'] for r in (120,200,240)]==[5,7,7]
        assert after['pinned_already_fixed_pair_distance_m']['median']==33.708
        assert after['original_unpaired_nearest_peak_m']['median']==21.264
    print(json.dumps(dict(location_lock_sha256=sha(HERE/'location_lock.json'),result_sha256=sha(HERE/'result.json'),
                         existing_blind_sha256=a['source_blind_sha256'],eligible_references=b['eligible_events']),indent=2))


if __name__=='__main__':
    main()
