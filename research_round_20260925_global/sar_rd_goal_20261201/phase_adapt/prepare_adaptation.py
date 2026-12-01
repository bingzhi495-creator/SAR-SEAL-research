"""Select mutually exclusive train-only charts and project their measured complex RD."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import sys
from xml.etree import ElementTree as ET

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"weak_ranking"))
from phase_projection import project
from source_roles import read_roles, source_object


def sample(args):
    roles=read_roles(args.roles)
    queue={tag:defaultdict(list) for tag in ("ship","nonship")}
    inventory={}
    roots=[args.intake/"train",args.intake/"publisher_nonship/train"]
    for path in sorted(set(p for root in roots for p in root.glob("*-vh-*-VD_*_rescaled.npy"))):
        key=re.search(r"VD_(\d+)_rescaled",path.name)[1]
        if key in inventory:
            continue
        f=path.with_name(f"DB_OPENSAR_VD_{key}.xml")
        xml=ET.parse(f).getroot()
        scene=xml.findtext('SARData/SARProduct'); swath=xml.findtext('SARData/SLCSwath')
        objects=[]
        for s in xml.findall('.//List_of_ships/Ship'):
            ref=source_object(s,scene,swath,roles)
            if ref is None:
                raise ValueError("Source association missing")
            role=('ship' if ref['is_vessel'] else 'nonship') if ref['is_vessel'] is not None and ref['confidence'] in ('HIGH','MEDIUM') else 'unknown'
            b=s.find('BoundingBox'); box=None
            if b is not None:
                left,top,right,bottom=[float(b.findtext(n)) for n in ('Left','Top','Right','Bottom')]
                box=[max(0.,left-1),max(0.,top-1),min(512.,right),min(512.,bottom)]
                if box[2]<=box[0] or box[3]<=box[1]: box=None
            objects.append(dict(event=ref['detect_id'],role=role,confidence=ref['confidence'],box=box))
        # An unlocated uncertain object cannot be safely protected during feature assignment.
        if any(o['box'] is None for o in objects):
            continue
        high={o['role'] for o in objects if o['confidence']=='HIGH'}
        if 'ship' in high:
            group='ship'
        elif 'nonship' in high and not any(o['role']=='ship' for o in objects):
            group='nonship'
        else:
            continue
        inventory[key]=dict(id=key,scene=scene,group=group,objects=objects,rc=str(path.resolve()),xml=str(f.resolve()))
        queue[group][scene].append(key)
    rng=random.Random(23)
    for scenes in queue.values():
        for ids in scenes.values(): rng.shuffle(ids)
    seen=set(); chosen=[]; totals=Counter()
    for cycle in range(120):
        before=len(chosen)
        for group in ('ship','nonship'):
            for scene,ids in sorted(queue[group].items()):
                if totals[group]>=120: break
                while ids:
                    obj=inventory[ids.pop()]
                    events={(scene,r['event']) for r in obj['objects']}
                    if events&seen: continue
                    seen.update(events);chosen.append(obj);totals[group]+=1
                    break
        if before==len(chosen):break
    if totals!={'ship':120,'nonship':120} or len({r['scene'] for r in chosen})!=10:
        raise ValueError(f'Insufficient 10-acquisition disjoint cohort {totals}')
    return chosen


def main(args):
    chosen=sample(args)
    selection=json.loads(args.selection.read_text())['selected']
    if selection['sign']!=1 or selection['migrate'] is not True: raise ValueError('Unrecognised calibration')
    args.output.mkdir(exist_ok=True,parents=True)
    counts={r:dict(Counter(x['scene'] for x in chosen if x['group']==r)) for r in ('ship','nonship')}
    args.summary.write_text(json.dumps(dict(seed=23,charts=240,counts=counts,object_roles=dict(Counter(o['role'] for x in chosen for o in x['objects']))),indent=2)+'\n',encoding='utf8')
    (args.output/'records_private.json').write_text(json.dumps(chosen),encoding='utf8')
    for i,rec in enumerate(chosen):
        out=args.output/(rec['id']+'.npy')
        if not out.is_file():
            z=project(np.load(rec['rc'],allow_pickle=False),ET.parse(rec['xml']).getroot(),args.safe,1,True)
            tmp=out.with_suffix('.new.npy');np.save(tmp,z,allow_pickle=False);tmp.replace(out)
        if (i+1)%40==0:print('train projections',i+1,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('intake','roles','safe','selection','output','summary'):
        p.add_argument('--'+name,type=Path,required=True)
    main(p.parse_args())
