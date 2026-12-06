"""Transfer the locked Finnish geolocation to the unchanged public 3244 peaks."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy
from types import FunctionType, SimpleNamespace

import numpy as np
from pyproj import Geod
from pyproj.enums import TransformDirection
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BLIND = ROOT/'deepowt_3244_blind_fixed_controls'
FINLAND = ROOT/'finland_native_peak_ground_inversion'/'study.py'
parent = runpy.run_path(str(BLIND/'scan.py'))
fin = runpy.run_path(str(FINLAND))
geo,adm,meta,utm = (parent[k] for k in ('geo','adm','meta','UTM'))
NAME = parent['NAME']
SPEED, STEP, RADII, N = (fin[k] for k in ('SPEED','STEP','RADII','N'))
CLOCKS = ('original_clock','alternative_clock')
MODES = ('old_center','rectangle_midpoint',*(f'{c}/{s:+g}_m_s' for c in CLOCKS for s in SPEED))
PRIMARY = 'original_clock/+0_m_s'
EARTH = Geod(ellps='WGS84')
MATCH_RADIUS = 200


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((BLIND/name).read_bytes())


def save(path, value, transport_key=None):
    body = (json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    if path.exists():
        a,b = json.loads(path.read_bytes()),json.loads(body)
        if transport_key is not None:
            for x in (a,b):
                x.pop(transport_key)
        if a!=b:
            raise ValueError(f'Pre-existing locked scientific fields differ: {path.name}')
    else:
        path.write_bytes(body)
    return file_sha(path)


def indexed_key(row):
    return tuple(row[1:5])


def reported_center(row):
    return np.array(utm.transform(*row[-2:],direction=TransformDirection.INVERSE))


def observed_field(opportunities,proposals):
    run = {}
    for group,plan in opportunities.items():
        burst = plan['burst']
        by_start = {start:[key for key,_ in rows] for start,(rows,*_) in plan['scan'].items()}
        indexes = {start:{key:i for i,key in enumerate(cells)} for start,cells in by_start.items()}
        proposed = defaultdict(set)
        for row in proposals[group]:
            key = indexed_key(row)
            source = tuple(np.floor(reported_center(row)/STEP).astype(int))
            proposed[key].add(indexes[row[2]][source])
        run[group] = (burst, proposed,
                      {start:dict(grid=cs, limits=[v for _,v in plan['scan'][start][0]]) for start,cs in by_start.items()})
    return run


def position_fit(config, opportunities, proposals, final):
    measured = observed_field(opportunities,proposals)
    native_geo = SimpleNamespace(xyz=geo.xyz, inverse=geo.inverse, two_way=geo.two_way, C=geo.C, FS=config['fs'])
    production = dict(orbit=config['orbit'],carrier=config['freq'])
    geometry = {}
    for g,(burst, _,groups) in measured.items():
        h=burst['p']
        origin=geo.C/2*(h['rank']*h['pri']+h['swst']+config['seconds'])
        clocks = np.full(burst['nr'],np.nan)
        for start,t in burst['reads']:
            clocks[start:start+N]=t
        geometry[g] = ({s: part|{'origin':origin} for s,part in groups.items()},dict(q=h,t=clocks))
    predicted = {}
    for rows in final.values():
        for peak in rows:
            key = indexed_key(peak)
            if key in predicted:
                continue
            g,start,_,_ = key
            _, candidates,_ = measured[g]
            used = sorted(candidates[key])
            assert used
            boxes,native=geometry[g]
            center,parts=fin['fit_native'](peak,boxes,native_geo,production,native,start,used)
            locs = dict(old_center=reported_center(peak),rectangle_midpoint=center)
            costs = {}
            for clock,items in parts.items():
                for v,(pos,cost) in zip(SPEED,items,strict=True):
                    mode=f'{clock}/{v:+g}_m_s'
                    locs[mode]=pos
                    costs[mode]=cost
            predicted[key]=(locs,costs,len(used))
    return predicted


def ranges(a,b):
    # Both inputs broadcast on their last dimension, which is (longitude,latitude).
    x1,y1,x2,y2 = np.broadcast_arrays(a[...,0],a[...,1],b[...,0],b[...,1])
    return EARTH.inv(x1,y1,x2,y2)[2]


def convert(xy):
    grid=np.asarray(xy,dtype=float).reshape(-1,2)
    return np.stack(geo.inverse(*grid.T),axis=1)


def summarize(data):
    x=np.asarray(data,dtype=float)
    x=x[np.isfinite(x)]
    if not len(x):
        return dict(n=0)
    return dict(n=len(x),minimum=round(float(x.min()),3),median=round(float(np.median(x)),3),
                maximum=round(float(x.max()),3),p90=round(float(np.percentile(x,90)),3))


def make_lock(predictions,final,blind_hash,config):
    methods={}
    for method,rows in final.items():
        records=[predictions[indexed_key(row)] for row in rows]
        by_mode={mode:convert([record[0][mode] for record in records]) for mode in MODES}
        clock_gaps={f'{s:+g}_m_s':summarize(ranges(by_mode[f'{CLOCKS[0]}/{s:+g}_m_s'],by_mode[f'{CLOCKS[1]}/{s:+g}_m_s']))
                    for s in SPEED}
        raw=np.asarray([[r[0][mode] for mode in MODES] for r in records],dtype='<f8')
        methods[method]=dict(locked_peak_count=len(rows),proposal_cells_per_peak=Counter(r[2] for r in records),
            location_sha256=sha256(raw.tobytes()).hexdigest(),
            old_center_shift_m={mode:summarize(ranges(a,by_mode['old_center'])) for mode,a in by_mode.items()},
            speed_shift_m={mode:summarize(ranges(a,by_mode[PRIMARY])) for mode,a in by_mode.items() if mode.startswith(CLOCKS[0])},
            clock_disagreement_m=clock_gaps,
            solver_cost_bins_squared={mode:summarize([r[1][mode] for r in records]) for mode in MODES[2:]})
    return dict(source_blind_sha256=blind_hash,source_prelock_sha256=file_sha(BLIND/'prelock.json'),
        finland_method_sha256=file_sha(FINLAND),study_code_sha256=file_sha(Path(__file__)),
        protocol_sha256=file_sha(HERE/'PROTOCOL_ZH.md'),methods=methods,geo_modes=list(MODES),
        native_fs_hz=config['fs'],carrier_hz=config['freq'],native_range_spacing_m=geo.C/(2*config['fs']),
        reference_positions_read=0,positions_persisted=False,same_detector_and_dedup=True)


def match(matrix,radius):
    allowed=matrix<=radius
    rr,cc=linear_sum_assignment(np.where(allowed,matrix,1.e9))
    return ((rr[allowed[rr,cc]],cc[allowed[rr,cc]]),allowed)


def compare_references(cache,opportunities,final,predictions,lock_hash):
    assert file_sha(HERE/'location_lock.json')==lock_hash
    domain = meta['registry'](cache)[NAME]
    refs, license_receipt = adm['labeled_events']({NAME:domain})
    ids=[]
    for _,point,test,_,_ in refs[NAME][0]:
        x,y = geo.equal_area(point.x,point.y)
        cell = (math.floor(x/STEP),math.floor(y/STEP))
        starts = {g:plan['cells'][cell] for g,plan in opportunities.items() if cell in plan['cells']}
        if starts:
            ids.append(((point.x,point.y),test,starts))
    stats={}
    reference_ll=np.asarray([item[0] for item in ids],dtype=float).reshape(-1,2)
    orig=read('association.json')
    for arm,rows in final.items():
        simultaneous = np.asarray([[windows.get(row[1])==row[2] for row in rows] for _,_,windows in ids],dtype=bool).reshape(len(ids),len(rows))
        positions={mode:convert([predictions[indexed_key(row)][0][mode] for row in rows]) for mode in MODES}
        distances={mode:np.where(simultaneous,ranges(reference_ll[:,None,:],point[None,:,:]),np.inf)
                   for mode,point in positions.items()}
        old_r, old_c = match(distances['old_center'],MATCH_RADIUS)[0]
        unmatched = np.ones(len(ids),dtype=bool)
        unmatched[old_r]=False
        outputs={}
        for mode,matrix in distances.items():
            per_radius={}
            nearest=matrix.min(axis=1) if matrix.shape[1] else np.full(len(ids),np.inf)
            pinned=matrix[old_r,old_c]
            original=distances['old_center'][old_r,old_c]
            for radius in RADII:
                (r,c), allowed = match(matrix,radius)
                per_radius[radius]=dict(matched=int(len(r)), matched_distance_m=summarize(matrix[r,c]),
                        nearby_alternative_alarms=int(allowed.any(axis=0).sum()-len(r)),
                        pinned_pairs_inside=int(np.count_nonzero(pinned<=radius)))
            (r,c),_=match(matrix,MATCH_RADIUS)
            outputs[mode]=dict(radii_m=per_radius,pinned_old_200m_pairs=len(old_r),
                               pinned_already_fixed_pair_distance_m=summarize(pinned),
                               pinned_distance_change_m=summarize(pinned-original),
                               original_unpaired_nearest_peak_m=summarize(nearest[unmatched]),
                               nearest_peak_m=summarize(nearest),
                               shared_old_200m_pairs=len(set(zip(old_r,old_c))&set(zip(r,c))),
                               original_unpaired_newly_matched_200m=int(unmatched[r].sum()))
        for radius in RADII:
            assert outputs['old_center']['radii_m'][radius]['matched']==orig['arms'][arm]['same_group_and_window']['radii_m'][str(radius)]['matched']
        stats[arm]=outputs
    return dict(location_lock_sha256=lock_hash,total_expert_events=len(refs[NAME][0]),eligible_events=len(ids),
                eligible_author_test=sum(r[1] for r in ids),references=license_receipt,arms=stats,
                target_identity_confirmed=False,official_application_scoring=False,positions_persisted=False)


def run(cache):
    captured={}
    config={}
    def scan(options,g,plan):
        config.update(options)
        result=parent['scan_group'](options,g,plan)
        captured[g]=result[0]['original']
        return result
    def save_old(name,value):
        result=read(name)
        check=json.loads(json.dumps(value,allow_nan=False))
        if result!=check:
            raise ValueError(f'Original blind receipt not bitwise equivalent: {name}')
        return file_sha(BLIND/name)
    def verify(cache,opportunities,final,blind_hash):
        predictions=position_fit(config,opportunities,captured,final)
        lock=make_lock(predictions,final,blind_hash,config)
        destination=HERE/'location_lock.json'
        if destination.exists():
            earlier=json.loads(destination.read_bytes())
            if earlier['study_code_sha256']!=lock['study_code_sha256']:
                def core(p):
                    return {k:v for k,v in p.items() if k!='study_code_sha256'}
                if json.loads(json.dumps(core(earlier)))!=json.loads(json.dumps(core(lock))):
                    raise ValueError('Blind locations changed on the reference-adapter repair')
                repaired=HERE/'location_lock_pre_reference_repair.json'
                prior_bytes=destination.read_bytes()
                if repaired.exists() and repaired.read_bytes()!=prior_bytes:
                    raise ValueError('Historical first location lock differs')
                repaired.write_bytes(prior_bytes)
                destination.write_text(json.dumps(lock,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
        digest=save(HERE/'location_lock.json',lock)
        print('LOCKED_LOCATIONS',digest,flush=True)
        scored=compare_references(cache,opportunities,final,predictions,digest)
        end=save(HERE/'result.json',scored,transport_key='references')
        print('GEOLOCATION',end,{arm: {m: [v['radii_m'][r]['matched'] for r in RADII] for m,v in modes.items()}
                                for arm,modes in scored['arms'].items()},flush=True)
        return read('association.json')
    inherited=parent['run']
    wrap=FunctionType(inherited.__code__,inherited.__globals__ | {'scan_group':scan,'save':save_old,'check_truth':verify})
    wrap(cache,False)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('public_catalogue_cache',type=Path)
    opt=cli.parse_args()
    run(opt.public_catalogue_cache)
