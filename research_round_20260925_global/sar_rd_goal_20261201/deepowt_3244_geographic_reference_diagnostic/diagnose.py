"""Replay 3244 blind provenance before post hoc matched geographic attribution."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import runpy
from types import FunctionType

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/'deepowt_3244_blind_fixed_controls'
prior = runpy.run_path(str(SOURCE/'scan.py'))
geo,adm,meta,UTM = (prior[k] for k in ('geo','adm','meta','UTM'))
STEP, RADII, NAME = (prior[k] for k in ('STEP','RADII','NAME'))
OFFSETS = [(x,y) for x,y in product(range(-16,17),repeat=2)
           if (x>0 or (x==0 and y>0)) and 4<=x*x+y*y<=256]
SUPPORT_LIMITS = np.array([256,32,1,2],dtype=float)


def read(name):
    return json.loads((SOURCE/name).read_bytes())


def signature(path):
    return sha256(path.read_bytes()).hexdigest()


def compare(a,b):
    la,ha,fa,ga = a
    lb,hb,fb,gb = b
    da = abs((la+ha-lb-hb)*.5)
    q = abs((fa+ga-fb-gb)*.5)
    return np.array((da, abs(ha-la-hb+lb), abs(ga-fa-gb+fb), min(q%64,64-q%64))) / SUPPORT_LIMITS


def projected_reference(source,opportunities):
    points = [np.array(geo.equal_area(point.x,point.y),dtype=float) for _,point,_,_,_ in source]
    known = np.asarray([UTM.transform(*p) for p in points])
    cells = {g:{key:(s,bnd) for s,(part,*_) in tab['scan'].items() for key,bnd in part}
             for g,tab in opportunities.items()}
    references = []
    for location,xy in zip(points,known,strict=True):
        center = tuple(math.floor(v/STEP) for v in location)
        got = [(g,b[center]) for g,b in cells.items() if center in b]
        if not got:
            continue
        (g,(window,bounds)), = got
        references.append((tuple(xy),g,window,center,location,bounds))
    return references,cells,known


def mirror_controls(references,cells,known):
    retained = []
    for xy,g,w,center,location,bounds in references:
        matches = []
        for x,y in OFFSETS:
            members = ((center[0]+x,center[1]+y),(center[0]-x,center[1]-y))
            if any(k not in cells[g] or cells[g][k][0]!=w for k in members):
                continue
            delta = np.array([x,y])*STEP
            both = (UTM.transform(*(location+delta)),UTM.transform(*(location-delta)))
            distances = np.linalg.norm(np.asarray(both)[:,None,:]-known[None,:,:],axis=2)
            centre_distances = np.linalg.norm(np.asarray(both)-xy,axis=1)
            if distances.min() < 480 or centre_distances.min()<500 or centre_distances.max()>4000:
                continue
            fits = np.stack([compare(bounds,cells[g][m][1]) for m in members])
            if np.any(fits>1):
                continue
            criterion = float(fits.max()), float(centre_distances.mean()), x,y
            matches.append((criterion,both))
        if matches:
            _, pair = min(matches,key=lambda v:v[0])
            retained.append(((xy,g,w),(pair[0],g,w),(pair[1],g,w)))
    return retained


def distances(refs,alarms):
    d = np.full((len(refs),len(alarms)),np.inf)
    for i,((x,y),g,w) in enumerate(refs):
        for j,(_,g1,w1,_,_,a,b) in enumerate(alarms):
            if g1==g and w1==w:
                d[i,j] = math.hypot(a-x,b-y)
    return d


def count(d,radius):
    allowed = d<=radius
    u,v = linear_sum_assignment(np.where(allowed,d,1.e9))
    matched = int(allowed[u,v].sum())
    remove = int(np.sum(allowed.any(axis=0)))
    return dict(points_with_alarm=int(np.sum(allowed.any(axis=1))), one_to_one=matched,
                alarms_removed_by_geographic_mask=remove, additional_nearby_alarms=remove-matched,
                alerts_remaining=d.shape[1]-remove)


def diagnostic(cache, opportunities, alarms, blind_hash):
    assert blind_hash==signature(SOURCE/'blind.json')
    geom = meta['registry'](cache)[NAME]
    records, receipt = adm['labeled_events']({NAME:geom})
    refs,cells,known = projected_reference(records[NAME][0],opportunities)
    mirrored = mirror_controls(refs,cells,known)
    keep = [(r[0],r[1],r[2]) for r in refs]
    arms = {}
    for key,z in alarms.items():
        ds = distances(keep,z)
        controls = [distances([row[i] for row in mirrored],z) for i in range(3)]
        arms[key] = dict(alarms=len(z),all_admitted={r:count(ds,r) for r in RADII},
                         mirror_matched={side:{r:count(d,r) for r in RADII} for side,d in
                                         zip(('target','mirror_positive','mirror_negative'),controls,strict=True)})
    for key,out in arms.items():
        expected = read('association.json')['arms'][key]['same_group_and_window']['radii_m']
        assert all(out['all_admitted'][r]['one_to_one']==expected[str(r)]['matched'] for r in RADII)
    result = dict(source_blind_sha256=blind_hash, source_prelock_sha256=signature(SOURCE/'prelock.json'),
                  protocol_sha256=signature(HERE/'PROTOCOL_ZH.md'),licensed_source_receipt=receipt,
                  all_expert_events=len(records[NAME][0]),admitted_events=len(refs),
                  mirror_pairs=len(mirrored),unmatched_mirror_events=len(refs)-len(mirrored),
                  arms=arms,coordinates_persisted=False,uses_expert_positions=True,blind_detector_or_application_score=False)
    dest = HERE/'result.json'
    body = (json.dumps(result, indent=2,sort_keys=True)+'\n').encode()
    if dest.exists():
        earlier = json.loads(dest.read_bytes())
        current = json.loads(body)
        earlier.pop('licensed_source_receipt')
        current.pop('licensed_source_receipt')
        if earlier!=current:
            raise ValueError('Re-run changed the scientific geographic attribution fields')
    else:
        dest.write_bytes(body)
    return read('association.json')


def run(cache):
    def confirm_old_file(name,receipt):
        stored = read(name)
        expected = json.loads(json.dumps(receipt,allow_nan=False))
        if name=='association.json':
            # Association transport is recorded separately in this diagnostic. Compare its scientific fields.
            stored.pop('expert_receipts')
            expected.pop('expert_receipts')
        if stored != expected:
            raise ValueError(f'Reproduced original public source differed at {name}')
        return signature(SOURCE/name)
    parent = prior['run']
    run_locked = FunctionType(parent.__code__, parent.__globals__ | {'check_truth':diagnostic, 'save':confirm_old_file})
    run_locked(cache,False)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('public_catalogue_cache',type=Path)
    opt=p.parse_args()
    run(opt.public_catalogue_cache)
