"""Apply July absolute thresholds without target labels, then count historical references."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from shapely.geometry import Point,shape
from shapely.ops import unary_union
from shapely.prepared import prep

from measure import HERE,ROOT,read,write
from search import NEW, ring_sum, score_grid, suppress
from associate import associate


def blind():
    locked=read(HERE/'thresholds.json')
    maps=ROOT/'denmark_iw3_repeat'
    pending=defaultdict(list)
    total=0
    for group in NEW:
        report=read(maps/f'blind_{group}_120.json')
        assert report['used_ais'] is False
        for idx,part in enumerate(sorted(report['parts'],key=lambda p:p['suffix'])):
            with np.load(maps/'private'/str(group)/('sea_'+part['suffix']+'.npz'),allow_pickle=False) as z:
                m=z['mask']; a=z['power']; b=z['reference']
                xy=np.full((*m.shape,2),np.nan); xy[m]=z['xy']
            valid=m & np.isfinite(a) & np.isfinite(b) & (a>0) & (b>0)
            count=ring_sum(valid.astype(np.int32))
            core=ndimage.binary_erosion(valid,np.ones((3,3))) & (count>=100)
            total+=int(core.sum())
            for name,arr in [('rd',a),('focused',b)]:
                z=score_grid(arr,valid,core,count)
                cutoff=min(v for v in locked[name+'_120m'].values() if v is not None)
                rows,cols=np.where(core & (z>=cutoff) & (z==ndimage.maximum_filter(z,3,mode='constant',cval=-np.inf)))
                pending[name].extend((name,float(z[r,c]),group,idx,int(r),int(c),*xy[r,c]) for r,c in zip(rows,cols))
    assert total==read(ROOT/'denmark_rd_blind_search'/'blind_search.json')['summed_searched_native_cells']
    records={}
    for name,points in pending.items():
        selected=suppress(points)
        records[name]={k:None if cut is None else np.asarray([[p[2],*p[-2:]] for p in selected if p[1]>=cut],dtype=float).reshape(-1,3)
                       for k,cut in locked[name+'_120m'].items()}
    write('external_blind.json',dict(searched_grid_records=total,threshold_source='2020-07-19',
          new_date_reference_used_for_threshold_selection=False,
          alarms={k:{s:None if a is None else len(a) for s,a in v.items()} for k,v in records.items()}))
    return records


def evaluate(records):
    from shapely import from_wkb
    from pyproj import Transformer
    sys.path.extend([str(ROOT/'public_segment_geometry'),str(ROOT/'range_grid_validation')])
    from ais_extent import collect,seconds
    from ais_range import position
    anchor=ROOT/'denmark_rd_blind_search'
    old=read(anchor/'results.json')
    geometry=read(ROOT/'public_segment_geometry/private/matched_bursts.geojson')['features']
    nom={g:shape(geometry[g]['geometry']) for g in NEW}
    reports,crc=collect(ROOT/'new_public_intake/private/aisdk-2024-04-03.zip',prep(unary_union(list(nom.values())).envelope.buffer(.05)))
    forward=Transformer.from_crs(4326,32633,always_xy=True)
    reference={}
    for g,polygon in nom.items():
        t=sum(seconds(geometry[g]['properties'][k]) for k in ('raw_start','raw_end'))/2
        sea=prep(from_wkb((anchor/'private/new'/f'domain_{g}.wkb').read_bytes()))
        for key,series in reports.items():
            ll=position(series,t)
            if ll is not None and polygon.covers(Point(*ll)):
                xy=np.array(forward.transform(*ll))
                if sea.covers(Point(*xy)):
                    reference.setdefault(key,{})[g]=xy
    n=len(reference)
    assert n==old['unique_evaluable_references'] and crc==old['historical_daily_archive_member_crc32']
    result={}
    for name,methods in records.items():
        result[name]={}
        for kind,a in methods.items():
            if a is None:
                result[name][kind]=None
                continue
            outcome={'alarms':len(a)}
            for rad in (120,240):
                selected,_=associate(a,reference,rad)
                h=len(selected)
                outcome[str(rad)]=dict(matched=h,missed=n-h,unassociated=len(a)-h)
                if kind=='fixed_four':
                    prior=old['outcomes'][name]['z4']
                    assert len(a)==prior['alarms'] and h==prior[f'within_{rad}m']['reference_matches']
            result[name][kind]=outcome
    write('external.json',dict(pass_date='2024-04-03',partial_references=n,
          area_km2=read(anchor/'blind_search.json')['combined_exposure_km2'],methods=result,
          true_precision=None,true_recall=None,true_false_alarms_per_1000_km2=None))


if __name__=='__main__':
    evaluate(blind())
