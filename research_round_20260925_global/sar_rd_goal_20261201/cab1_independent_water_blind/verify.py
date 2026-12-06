"""Validate the independent CAB1 geometry, blind and reference receipts offline."""
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(filename):
    return json.loads((HERE/filename).read_bytes())


def hash_file(filename):
    return sha256((HERE/filename).read_bytes()).hexdigest()


def main():
    lock,blind,refs = [read(f) for f in ('prelock.json','blind.json','association.json')]
    assert lock['source_sha256']==hash_file('scan.py') and lock['protocol_sha256']==hash_file('PROTOCOL_ZH.md')
    assert blind['prelock_sha256']==hash_file('prelock.json') and refs['blind_sha256']==hash_file('blind.json')
    assert lock['echo_bytes']==lock['wet_reference_positions_read']==blind['reference_positions_read']==0
    assert not refs['absolute_false_alarm_truth'] and not refs['scoring'] and not blind['alarm_positions_retained']
    scene = lock['geometry']
    assert scene['supported_cells']==blind['supported_cells']==sum(scene['windows'].values())
    assert scene['supported_cells']*.0625==scene['ocean_km2']==blind['ocean_km2']
    assert scene['omitted_cells_due_to_budget']+scene['supported_cells']==scene['physically_supported_before_budget']
    assert scene['object_bytes']==blind['readout']['bytes']==sum(o['bytes'] for o in blind['readout']['objects'])
    assert scene['object_count']==len({x['url'] for x in blind['readout']['objects']})
    assert all('?' not in x['url'] and x['status']==200 and len(x['sha256'])==64 for x in blind['readout']['objects'])
    assert refs['eligible_water_points']<=refs['expert_water_references']
    for name, outcomes in refs['arm_proximity'].items():
        assert outcomes['alerts']==blind['blind_arms'][name]['final_blind_alerts']
        for scope in ('same_group','same_group_and_window'):
            n = [outcomes[scope][str(v)]['water_points_near_alert'] for v in (120,200,240)]
            assert n==sorted(n) and n[-1]<=refs['eligible_water_points']
    print(json.dumps(dict(cells=scene['supported_cells'],ocean_km2=scene['ocean_km2'],echo_bytes=scene['object_bytes'],
                         objects=scene['object_count'],prelock_sha256=hash_file('prelock.json'),
                         blind_sha256=hash_file('blind.json'),association_sha256=hash_file('association.json')),indent=2))


if __name__=='__main__':
    main()
