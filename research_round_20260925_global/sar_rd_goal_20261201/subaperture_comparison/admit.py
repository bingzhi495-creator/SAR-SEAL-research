"""Recover the five earlier, already admitted anonymous proposals and measured VH sources."""
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
sys.dont_write_bytecode = True

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = Path('D:/SAR_PUBLIC_RD_CONTINUATION_20261201/subaperture_comparison/private')
PRIOR = ROOT / 'gfw_candidate_transfer'
DAYS = ('20200407','20200421','20200511','20200514','20200630')


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf8')


def source_files():
    found = {}
    for subdir in ('intake_local/full_training/train', 'intake_local/full_training/publisher_nonship/train',
                   'intake_local/train', 'intake_local/publisher_nonship/train',
                   'third_development_signal/private/native','third_development_signal/additional/20200514/private/native'):
        for p in sorted((ROOT / subdir).glob('*-vh-*-VD_*_rescaled.npy')):
            key = re.search(r'VD_(\d+)_rescaled',p.name)[1]
            found.setdefault(key,p)
    for p in (CACHE/'native').glob('*-vh-*-VD_*_rescaled.npy'):
        found.setdefault(re.search(r'VD_(\d+)_rescaled',p.name)[1],p)
    return found


def main():
    sys.path.insert(0, str(PRIOR))
    from target import early, Grid, xyz, power, window
    old = early()
    assert sorted(old) == list(DAYS)
    sources = source_files(); rows = []; summary={}; missing=[]
    for day in DAYS:
        truth, tiles = old[day]
        ref = cKDTree(np.stack([r[1] for r in truth]))
        with np.load(PRIOR/'private'/(day+'.npz'), allow_pickle=False) as z:
            scores, labels = z['base'], z['y']
        wanted = set(zip(scores,labels)); selected = defaultdict(list)
        for key, xml, slc, rd, props, water, tileshape in sorted(tiles,key=lambda t:int(t[0])):
            assert water is None and tileshape is None
            grid = Grid(xml); boxes=np.array(props['boxes']).reshape(-1,4)
            for j, base in enumerate(props['scores']):
                if (base,0) not in wanted and (base,1) not in wanted: continue
                center = ((boxes[j,:2]+boxes[j,2:])/2).tolist()
                hits=ref.query_ball_point(xyz(*grid.geo(*center)),200)
                if len(hits)!=1: continue
                event=hits[0]; role,world=truth[event]
                if role not in ('ship','nonship'): continue
                label=int(role=='ship'); coord=grid.grid(*center)
                if (base,label) not in wanted or coord is None: continue
                if any(window(power(path),coord) is None for path in (slc,rd)): continue
                selected[(base,label)].append(dict(day=day,key=key,xml=str(xml),x=center[0],y=center[1],
                    label=label,world=world.tolist(),base=base,event=int(event),
                    rc=str(sources[key]) if key in sources else None))
        admitted=[]; ids=[]
        for index,(base,label) in enumerate(zip(scores,labels)):
            options=selected[base,label];assert len(options)==1,(day,'nonunique frozen row',len(options))
            row=options[0];ids.append(row['event']);row['old_row']=index
            if row['rc'] is not None:admitted.append(row)
            else:missing.append(row['key'])
        assert ids==sorted(set(ids))
        rows.extend(admitted)
        summary[day]=dict(prior_event_count=len(scores),true_vh_count=len(admitted),
            true_vh_chips=len({r['key'] for r in admitted}),ship=sum(r['label'] for r in admitted),
            explicit_nonship=sum(1-r['label'] for r in admitted),missing_native=len(scores)-len(admitted))
    write(CACHE/'selection.json',rows);write(CACHE/'missing_keys.json',sorted(set(missing)));write(HERE/'admission.json',summary)


if __name__=='__main__':main()
