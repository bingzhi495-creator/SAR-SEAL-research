"""Reconcile author events to actual July loss windows. Only aggregate summaries are written."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import cdist
from shapely.geometry import Point

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('SAR_RD_RESEARCH_ROOT',HERE.parent))
sys.path[:0] = [str(HERE.parent/'dense_ssl_probe'),str(ROOT/'dense_later_replay'),str(ROOT)]
from inputs import schedule, EARLY, LATER, SEEDS, adapt, get, retained, scan, split
from grid import common
from build_source_event_map import collapse

WIN = 128
ROLES = ('ship','nonship','uncertain')


def metadata(day):
    Affine = scan.geolibs()[0]
    if day in EARLY:
        _, folder, _, sea, props, grid, _, forward, _ = scan.geometry(day)
    else:
        folder, feat, sea, _, grid, _, forward, _ = common(day)
        props = feat['properties']
    base = grid*Affine.scale(2)
    groups = defaultdict(list)
    with (folder/'source.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['SLC_product_identifier']==props['product']:
                groups[row['detect_id']].append(row)
    events=[]
    for key, members in groups.items():
        ll = {(float(r['detect_lon']),float(r['detect_lat'])) for r in members}
        assert len(ll)==1 and key
        lon,lat = ll.pop()
        if not sea.covers(Point(lon,lat)):
            continue
        meta,_ = collapse(members)
        cert = meta['confidence'] or 'missing_or_conflict'
        flag = meta['is_vessel']
        role = ('ship' if flag else 'nonship') if cert in ('HIGH','MEDIUM') and flag is not None else 'uncertain'
        col,row = np.floor((~base)*forward.transform(lon,lat)).astype(int)
        lo,la = np.deg2rad([lon,lat])
        xyz = np.array([np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)])*6371008.8
        events.append(dict(role=role,confidence=cert,source=meta['source'] or 'missing_or_conflict',rows=len(members),xyz=xyz,
            row=int(row),col=int(col),region='outside_support',window=None,valid_loss=False,draws={}))
    return events


def breakdown(events):
    detail=Counter((p['role'],p['confidence'],p['source']) for p in events)
    return dict(events=len(events),source_rows=sum(v['rows'] for v in events),
            roles=dict(Counter(v['role'] for v in events)),by_confidence_source=[
                dict(role=k[0],confidence=k[1],source=k[2],events=n)
                for k,n in sorted(detail.items())])


def geometry(day,data):
    points=metadata(day)
    grouped=defaultdict(list)
    for p in points:grouped[adapt.tile_name(p['row'],p['col'])].append(p)
    src=data/'dense_polar_channels'/day
    later=day in LATER
    with np.load(data/'multidate_dense_control'/(day+'_domain.npz')) if later else np.load(src.parent/(day+'_patches.npz')) as saved:
        if not later:
            known_saved=saved['mask']
            target=saved['target']
            original=adapt.read_truth(day,data)[1]
            original_by_tile=defaultdict(list)
            for role,_,r,c in original: original_by_tile[adapt.tile_name(r,c)].append((role,r,c))
            independent=Counter((role,r,c) for role,_,r,c in retained(original,src))
        idx=0
        for name in get(src/'grid.json')['files']:
            with np.load(src/name) as z:
                ro,co=z['offset'];sr,sc,h,w=z['core'];r0,c0=ro+sr,co+sc
                core=z['domain'][sr:sr+h,sc:sc+w]
                candidates=grouped[name]
                for p in candidates:
                    i,j=p['row']-r0,p['col']-c0
                    if 0<=i<h and 0<=j<w and core[i,j]:
                        if later:p['region']='isolated' if saved[name[:-4]][i,j] else 'remainder'
                        else:p['region']=split(day,p['row'],p['col']) if adapt.inside(p['row'],p['col']) else 'guard'
                if later or split(day,r0,c0)!='train':continue
                rr,cc=np.ogrid[r0:r0+h,c0:c0+w]
                valid=core&adapt.inside(rr,cc)
                ships=np.zeros_like(core)
                low=np.zeros_like(core)
                for role,r,c in original_by_tile[name]:
                    if role=='ship':ships[r-r0,c-c0]=True
                    elif role=='uncertain':low[r-r0,c-c0]=True
                known=valid&((adapt.around(low)>10)|ships)
                heat=np.exp(-adapt.around(ships)**2/(2*1.5**2)).astype('f4')
                for i in range(0,h,WIN):
                    for j in range(0,w,WIN):
                        ih,jw=min(WIN,h-i),min(WIN,w-j)
                        sl=np.s_[i:i+ih,j:j+jw]
                        if not known[sl].any():continue
                        pad=((0,WIN-ih),(0,WIN-jw))
                        assert np.array_equal(known_saved[idx],np.pad(known[sl],pad))
                        assert np.array_equal(target[idx],np.pad(heat[sl],pad))
                        for p in candidates:
                            y,x=p['row']-r0-i,p['col']-c0-j
                            if p['region']=='train' and 0<=y<ih and 0<=x<jw:
                                assert p['window'] is None
                                p.update(window=idx,valid_loss=bool(known_saved[idx,y,x]),
                                         baseline_target=float(target[idx,y,x]))
                        idx+=1
        if later:
            expected=get(ROOT/'multidate_dense_control'/('scores_'+day+'.json'))['scopes']
            counts=Counter(v['role'] for v in points if v['region']!='outside_support')
            assert counts==expected['full_supported']['roles']
            assert Counter(v['role'] for v in points if v['region']=='isolated')==expected['external_supported']['roles']
            return points
        assert idx==len(known_saved)
        assert independent==Counter((p['role'],p['row'],p['col']) for p in points if p['region']!='outside_support')
        centers=((target==1)&known_saved).sum((1,2))
        area=get(HERE.parent/'dense_polar_channels'/'admission.json')[day]
        for region,c in area['roles'].items():
            assert dict(Counter(p['role'] for p in points if p['region']==region))==c
        seen_cells=Counter((p['row'],p['col']) for p in points if p['region']=='train' and p['role'] in ROLES[:2])
        conflict=sum(n>1 for n in seen_cells.values())
        assert conflict==0
        for p in points:
            if p['role']=='ship' and p['region']=='train':assert p['valid_loss'] and p['baseline_target']==1
            if p['role']=='nonship' and p['valid_loss']:assert p['baseline_target']<1
        assert centers.sum()==sum(p['role']=='ship' and p['valid_loss'] for p in points)
        return points,centers,dict(available_windows=idx,positive_windows=int((centers>0).sum()),region_cells=area['train_cells'],
            valid_loss_cells=int(known_saved.sum()),confirmed_center_cell_collisions=conflict)


def role_stats(points):
    result={}
    for role in ROLES[:2]:
        group=[p for p in points if p['role']==role and p['region']=='train']
        used=[p for p in group if p['valid_loss']]
        per={}
        for seed in SEEDS:
            amounts=[p['draws'][seed] for p in used]
            seen=[p for p in used if p['draws'][seed]>0]
            per[str(seed)]=dict(**breakdown(seen),presentations=sum(amounts),histogram=dict(sorted(Counter(amounts).items())))
        sets=[p for p in used if any(p['draws'].values())]
        both=[p for p in used if all(p['draws'].values())]
        result[role]=dict(training_interior=breakdown(group),loss_eligible=breakdown(used),
            by_seed=per,either_seed=breakdown(sets),both_seeds=breakdown(both),
            never_seen=breakdown([p for p in used if not any(p['draws'].values())]))
    return result


def registers(a,b):
    if not a or not b:
        return dict(early=len(a),late=len(b),early_with_neighbor=0,late_with_neighbor=0,one_to_one_max=0)
    dist=cdist(np.stack([p['xyz'] for p in a]),np.stack([p['xyz'] for p in b]))
    cutoff=2*6371008.8*np.sin(200/(2*6371008.8))
    mask=dist<=cutoff
    matching=maximum_bipartite_matching(csr_matrix(mask),perm_type='column')
    return dict(early=len(a),late=len(b),early_with_neighbor=int(mask.any(1).sum()),
            late_with_neighbor=int(mask.any(0).sum()),one_to_one_max=int((matching>=0).sum()))


def main(data):
    early={};center=[];meta={};out={}
    for day in EARLY:
        early[day],n,meta[day]=geometry(day,data)
        center.append(n)
    offsets=np.cumsum([0]+[len(c) for c in center])
    for seed in SEEDS:
        ids,_=schedule(center,seed)
        assert len(ids)==96 and ids.shape[1]==4
        exp=int(np.concatenate(center)[ids].sum())
        expected=get(HERE.parent/'dense_polar_channels'/'training.json')['fits'][f'aligned_{seed}']['center_exposures']
        assert exp==expected
        counts=np.bincount(ids.ravel(),minlength=int(offsets[-1]))
        for i,day in enumerate(EARLY):
            refs=early[day]
            for p in refs:
                p['draws'][seed]=int(counts[offsets[i]+p['window']]) if p['window'] is not None else 0
            meta[day].setdefault('sampled_windows',{})[seed]=dict(draws=int(counts[offsets[i]:offsets[i+1]].sum()),
                distinct=int(np.count_nonzero(counts[offsets[i]:offsets[i+1]])))
        assert sum(p['draws'][seed] for refs in early.values() for p in refs if p['role']=='ship' and p['valid_loss'])==exp
    pool=[p for day in EARLY for p in early[day]]
    for day,refs in early.items():
        out[day]=dict(windows=meta[day],regions={r:breakdown([p for p in refs if p['region']==r]) for r in ('train','guard','cal','outside_support')},
            exposures=role_stats(refs),unconfirmed_loss_cells=sum(p['valid_loss'] and p['role']=='uncertain' for p in refs),
            nonship_weak_target_positive_eligible=sum(0<p.get('baseline_target',0)<1 and p['role']=='nonship' and p['valid_loss'] for p in refs))
    late={d:geometry(d,data) for d in LATER}
    all_later=[p for d in LATER for p in late[d]]
    geo={}
    for label in ('all_train','loss_eligible','either_seed','both_seeds'):
        former=[p for p in pool if p['region']=='train' and (label=='all_train' or p['valid_loss']) and
                (label!='either_seed' or any(p['draws'].values())) and (label!='both_seeds' or all(p['draws'].values()))]
        geo[label]={}
        for day,pop in list(late.items())+[('both_late_dates',all_later)]:
            day_report={}
            for reg in ('all_supported','isolated','remainder'):
                cohort=[p for p in pop if (p['region']!='outside_support' if reg=='all_supported' else p['region']==reg)]
                day_report[reg]={}
                for role in ROLES[:2]:
                    a=[p for p in former if p['role']==role]
                    day_report[reg][role]={k:registers(a,[p for p in cohort if p['role']==k]) for k in ROLES}
            geo[label][day]=day_report
    between={k:registers([p for p in early[EARLY[0]] if p['region']=='train' and p['role']==k],
                        [p for p in early[EARLY[1]] if p['region']=='train' and p['role']==k]) for k in ROLES[:2]}
    result=dict(by_early_date=out,combined=role_stats(pool),training_dates_same_role_geographic_neighbors=between,
         later_within_200m=geo,all_cells_per_source_event_date_verified=True,
         interpretation='Author events within each date; cross-date position recurrence does not identify a ship or facility.')
    (HERE/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    main(parser.parse_args().data)
