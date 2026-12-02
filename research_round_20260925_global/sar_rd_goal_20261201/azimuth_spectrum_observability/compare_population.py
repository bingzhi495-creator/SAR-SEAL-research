"""Sample reference and uniformly nominated water locations on already-made blind maps."""
import argparse,csv
from collections import Counter,defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from shapely.geometry import Point
from spectrum_grid import HERE,ROOT,DAYS,GRID,prepare_path,read,dump,PATTERN
from sample import refs,prior,common,scan,ChipGeometry,inverse_bilinear


def cart(lon,lat):
    lo,la=np.deg2rad(lon),np.deg2rad(lat)
    return 6371008.8*np.stack([np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)],axis=-1)


def water(day,data):
    affine=scan.geolibs()[0]
    if day==DAYS[0]:
        _,folder,_,sea,props,grid,_,forward,inverse=scan.geometry(day)
        old=data/'ossdd_dense_detector'/day
    else:
        folder,feature,sea,_,grid,_,forward,inverse=common(day);props=feature['properties']
        old=data/'dense_later_replay'/day
    base=grid*affine.scale(2)
    ext={}
    if day!=DAYS[0]:
        with np.load(data/'multidate_dense_control'/(day+'_domain.npz')) as f:ext=dict(f)
    sets=defaultdict(list)
    for name in sorted(read(old/'grid.json')['files']):
        rp,cp=map(int,name[:-4].split('_'))
        with np.load(old/name) as z:
            sr,sc,h,w=z['core']
            mask=z['domain'][sr:sr+h,sc:sc+w]
            layers={'july':mask} if not ext else {'isolated':ext[name[:-4]]&mask,'remainder':(~ext[name[:-4]])&mask}
            for scope,m in layers.items():
                idx=np.flatnonzero(m)
                if len(idx):sets[scope].append((rp,cp,w,idx))
    pos=set()
    with (folder/'source.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['SLC_product_identifier']==props['product']:pos.add((float(row['detect_lon']),float(row['detect_lat'])))
    tree=cKDTree(cart(*np.array(sorted(pos)).T))
    result=[];ledger={}
    for scope,layers in sets.items():
        lens=[len(v[-1]) for v in layers];total=sum(lens);q=min(total,4096)
        rng=np.random.default_rng([20261203,603,int(day),{'july':0,'isolated':1,'remainder':2}[scope]])
        sample=np.sort(rng.choice(total,q,replace=False));offset=0
        pairs=[]
        for rp,cp,w,idx in layers:
            take=sample[(sample>=offset)&(sample<offset+len(idx))]-offset
            if len(take):
                loc=idx[take]
                pairs.extend(zip(rp+loc//w,cp+loc%w))
            offset+=len(idx)
        grid_rc=np.asarray(pairs);assert len(pairs)==q
        xx,yy=base*(grid_rc[:,1]+.5,grid_rc[:,0]+.5);lon,lat=inverse.transform(xx,yy)
        dist=tree.query(cart(lon,lat))[0]
        inside=np.array([sea.covers(Point(a,b)) for a,b in zip(lon,lat)])
        keep=(dist>600)&inside
        for j in np.flatnonzero(keep):
            result.append(dict(role='water',scope=scope,confidence='no_reference',box=None,x=xx[j],y=yy[j],lon=lon[j],lat=lat[j],rank=None,status='not_on_blind_grid'))
        ledger[scope]=dict(searchable_20m_cells=total,uniform_draws=q,inside_original_water=int(inside.sum()),
            water_over_600m_from_any_product_reference=int(keep.sum()),closest_surviving_water_to_known_m=float(np.min(dist[keep])) if keep.any() else None)
    return result,ledger


def measure(day,data,module=None):
    rows,forward=refs(day,data);other,ledger=water(day,data);rows.extend(other)
    lookup=cKDTree([[r['x'],r['y']] for r in rows])
    files,folder=prepare_path(day);shapes=read(folder/'native_shapes.json')
    for path in files:
        m=PATTERN.fullmatch(path.name);key=m[7];sw=int(m[6])
        geom=ChipGeometry.from_metadata(ET.parse(path.with_name('DB_OPENSAR_VD_'+key+'.xml')).getroot(),ROOT/'engineering_local/safe_annotations',shapes[key])
        corners=np.stack(forward.transform(geom.longitudes,geom.latitudes),axis=1);mid=corners.mean(0)
        idx=lookup.query_ball_point(mid,np.linalg.norm(corners-mid,axis=1).max()+100)
        if not idx:continue
        subset=[rows[i] for i in idx]
        rr,cc=inverse_bilinear(geom,np.array([r['lat'] for r in subset]),np.array([r['lon'] for r in subset]))
        interp=(rr>=0)&(cc>=0)&(rr<=511)&(cc<=511)
        if not interp.any():continue
        a=np.clip(np.rint((rr-2)/4).astype(int),0,len(GRID)-1)
        b=np.clip(np.rint((cc-2)/4).astype(int),0,len(GRID)-1)
        lat,lon=geom.geo(GRID[a],GRID[b]);xx,yy=forward.transform(lon,lat)
        dis=np.hypot(np.array([p['x'] for p in subset])-xx,np.array([p['y'] for p in subset])-yy)
        map_dir=data/(module or HERE.name)/day
        with np.load(map_dir/(key+'.npz')) as f:values=f['values'][:4,a,b]
        margin=np.minimum.reduce((rr,cc,511-rr,511-cc))
        for j in np.flatnonzero(interp&(dis<=60)):
            p=subset[j]
            power,real,phase,control_power=values[:,j]
            if not np.isfinite(values[:,j]).all() or min(power,control_power)<=0:
                if p['rank'] is None:p['status']='no_four_window_spectrum'
                continue
            rank=(float(margin[j]),-int(key))
            if p['rank'] is None or rank>p['rank']:
                p.update(status='measured',rank=rank,distance=float(dis[j]),chart=key,swath=sw,power=float(10*np.log10(power)),
                    phase_power=float(10*np.log10(control_power)),real=float(real),phase=float(phase))
    return rows,ledger


def matching(records,left,right,size):
    a=[p for p in records if p['role']==left and p['status']=='measured']
    b=[p for p in records if p['role']==right and p['status']=='measured']
    cost=np.full((len(a),len(b)),np.inf)
    for i,v in enumerate(a):
        for j,z in enumerate(b):
            if v['swath']!=z['swath'] or (right=='water' and v['chart']!=z['chart']):continue
            if size and prior.equivalent_ratio(v['box'],z['box'])>1.5:continue
            diff=abs(v['power']-z['power'])
            if diff<=1:cost[i,j]=diff
    high=len(a)+len(b)+1
    matrix=np.column_stack([np.where(np.isfinite(cost),cost,high*3),np.full((len(a),len(a)),high)])
    ix,jx=linear_sum_assignment(matrix)
    p=[(a[i],b[j]) for i,j in zip(ix,jx) if j<len(b)]
    graph=np.isfinite(cost)
    max_count=int((maximum_bipartite_matching(csr_matrix(graph),perm_type='column')>=0).sum()) if graph.size else 0
    assert len(p)==max_count
    return p,dict(edges=int(graph.sum()),left_with_any_match=int(graph.any(1).sum()),right_with_any_match=int(graph.any(0).sum()))


def differences(p):
    out=dict(pairs=len(p))
    for k in ('real','phase','real_minus_phase','power_difference_db'):
        if k=='real_minus_phase':diff=np.array([(x['real']-x['phase'])-(z['real']-z['phase']) for x,z in p])
        elif k=='power_difference_db':diff=np.array([abs(x['power']-z['power']) for x,z in p])
        else:diff=np.array([x[k]-z[k] for x,z in p])
        out[k]=dict(positive=int((diff>0).sum()),ties=int((diff==0).sum()),median=float(np.median(diff)) if len(diff)>=2 else None,
                    iqr=np.quantile(diff,[.25,.75]).tolist() if len(diff)>=4 else None)
    return out


def summary(values):
    valid=[p for p in values if p['status']=='measured']
    summaries={}
    for k in ('real','phase','power','phase_power','distance'):
        x=np.array([v[k] for v in valid])
        summaries[k]={'median':float(np.median(x)) if len(x) else None,'q25_q75':np.quantile(x,[.25,.75]).tolist() if len(x)>=4 else None}
    return dict(total=len(values),measured=len(valid),status=Counter(v['status'] for v in values),confidence=Counter(v['confidence'] for v in values),
                medians=summaries,maximum_to_grid_m=max([p['distance'] for p in valid],default=None))


def main(data):
    assert set(read(HERE/'blind.json'))==set(DAYS)
    pools=defaultdict(list);by_day={}
    for day in DAYS:
        r,source=measure(day,data);regions={}
        for scope in sorted(source):
            rr=[p for p in r if p['scope']==scope]
            pop={role:summary([p for p in rr if p['role']==role]) for role in ('ship','nonship','uncertain','water')}
            compare={}
            for name,left,right,size in [('ship_nonship_size','ship','nonship',True),('ship_nonship','ship','nonship',False),
                    ('ship_water','ship','water',False),('nonship_water','nonship','water',False)]:
                pairs,info=matching(rr,left,right,size)
                compare[name]=dict(**differences(pairs),**info)
                if day!=DAYS[0]:pools[scope,name].extend(pairs)
            regions[scope]=dict(population=pop,water_sampling=source[scope],compared=compare)
            print(day,scope,{k:(v['pairs'],v['real']['positive'],v['phase']['positive']) for k,v in compare.items()},flush=True)
        by_day[day]=regions
    combined=defaultdict(dict)
    for (scope,key),p in pools.items():combined[scope][key]=differences(p)
    dump(HERE/'results.json',dict(dates=by_day,later_same_date_pairs=combined,formal_confirmations='unscored'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);main(p.parse_args().data)
