"""Fix the whole searched interior, classical positions and source-trained positions before association."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.ops import unary_union

from geometry import CACHE,DATA,HERE,ROOT,write_atomic
sys.path.insert(0,str(ROOT/'denmark_rd_blind_search'))
from search import domain_geometry,ring_sum,score_grid,suppress

GROUPS=[1,4,7,10,13,16,19]


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(name,value):
    write_atomic(HERE/name,(json.dumps(value,indent=2,allow_nan=False)+'\n').encode())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    fixed=load(HERE/'workpoints.json')
    infos=[];polys=[];peaks=defaultdict(list)
    for group in GROUPS:
        report=load(HERE/f'grid_{group}.json');assert report['group']==group and not report['used_broadcast']
        pieces=[];detail=[]
        for index,item in enumerate(sorted(report['parts'],key=lambda r:r['suffix'])):
            suffix=item['suffix']
            with np.load(CACHE/str(group)/('sea_'+suffix+'.npz'),allow_pickle=False) as z:
                mask=z['mask'];pos=np.full((*mask.shape,2),np.nan);pos[mask]=z['xy'];rd=z['power'];fo=z['reference']
            valid=mask & np.isfinite(rd) & np.isfinite(fo) & (rd>0) & (fo>0)
            count=ring_sum(valid.astype(np.int32));core=ndimage.binary_erosion(valid,np.ones((3,3))) & (count>=100)
            poly,area=domain_geometry(pos,core);assert poly.is_valid and np.isclose(poly.area,area,rtol=.001,atol=.001)
            pieces.append(poly);detail.append({'suffix':suffix,'searched_cells':int(core.sum()),'projected_km2':poly.area/1e6})
            for name,arr in [('rd',rd),('focused',fo)]:
                scores=score_grid(arr,valid,core,count)
                rr,cc=np.where(core & (scores>0) & (scores==ndimage.maximum_filter(scores,3,mode='constant',cval=-np.inf)))
                peaks[name].extend((name,float(scores[r,c]),group,index,int(r),int(c),*pos[r,c]) for r,c in zip(rr,cc))
        domain=unary_union(pieces);assert domain.is_valid
        write_atomic(CACHE/f'domain_{group}.wkb',domain.wkb);polys.append(domain)
        infos.append({'group':group,'parts':detail,'group_union_km2':domain.area/1e6})
    union=unary_union(polys);assert union.is_valid
    area=union.area/1e6;cells=sum(p['searched_cells'] for g in infos for p in g['parts'])
    domains={f'domain_{g}.wkb':digest(CACHE/f'domain_{g}.wkb') for g in GROUPS}
    common={'groups':GROUPS,'uses_broadcast':False,'parts':infos,'summed_searched_native_cells':cells,
            'combined_exposure_km2':area,'source_crs':'EPSG:3035','private_file_commitments':domains}
    save('domain.json',common)
    measurements={};settings={};cap=math.floor(area/100)
    for name in ('rd','focused'):
        kept=suppress(peaks[name]);vv=fixed['vv_cutoffs'][name];vh=fixed['vh_cutoffs'][name]
        for key,cut in [('z4',4.),('vv_strict',vv['strict']),('vh_strict',vh['strict']),('capped',None)]:
            k=name+'_'+key
            if key!='capped' and cut is None:
                settings[k]={'established':False,'threshold':None,'alarms':None};continue
            selected=kept[:cap] if key=='capped' else [p for p in kept if p[1]>=cut]
            measurements[k]=np.array([[p[2],*p[-2:]] for p in selected],dtype=float).reshape(-1,3)
            settings[k]={'established':True,'threshold':cut,'alarms':len(selected),'total_alarm_cap':cap if key=='capped' else None}
    np.savez(CACHE/'classical.npz',**measurements);save('classical.json',dict(methods=settings,uses_broadcast=False,
              positions_digest=digest(CACHE/'classical.npz'),domain_receipt=digest(HERE/'domain.json')))


def seal(cnn_manifest,cnn_positions):
    domain=load(HERE/'domain.json');classic=load(HERE/'classical.json');cnn=load(cnn_manifest)
    assert classic['domain_receipt']==digest(HERE/'domain.json') and classic['positions_digest']==digest(CACHE/'classical.npz')
    assert cnn['uses_broadcast'] is False and cnn['source_crs']=='EPSG:3035' and cnn['groups']==GROUPS
    assert cnn['domain_receipt']==digest(HERE/'domain.json') and cnn['positions_digest']==digest(cnn_positions)
    assert cnn['actual_searched_cells']==domain['summed_searched_native_cells'] and np.isclose(cnn['combined_exposure_km2'],domain['combined_exposure_km2'])
    methods={k:v for k,v in classic['methods'].items() if v['established']}
    combined={}
    with np.load(CACHE/'classical.npz',allow_pickle=False) as data:
        for k in data.files:combined[k]=data[k]
    with np.load(cnn_positions,allow_pickle=False) as data:
        for k,v in cnn['methods'].items():
            assert k.startswith('cnn_') and k not in methods
            a=data[k];assert a.ndim==2 and a.shape[1] in (3,4) and len(a)==v['alarms']
            combined[k]=np.asarray(a[:,:3],dtype=float);methods[k]=v
    assert set(combined)==set(methods)
    for k,a in combined.items():
        assert np.isfinite(a).all() and set(a[:,0])<=set(GROUPS) and len(a)==methods[k]['alarms']
        assert not cKDTree(a[:,1:]).query_pairs(240)
    np.savez(CACHE/'blind_positions.npz',**combined)
    commitments=domain['private_file_commitments'].copy();commitments['blind_positions.npz']=digest(CACHE/'blind_positions.npz')
    save('blind.json',dict(groups=GROUPS,methods=methods,uses_broadcast=False,source_crs='EPSG:3035',
         combined_exposure_km2=domain['combined_exposure_km2'],private_file_commitments=commitments,
         unavailable_workpoints={k:v for k,v in classic['methods'].items() if not v['established']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('build','seal'));p.add_argument('--cnn-manifest',type=Path);p.add_argument('--cnn-positions',type=Path)
    args=p.parse_args()
    if args.mode=='build':build()
    else:seal(args.cnn_manifest,args.cnn_positions)
