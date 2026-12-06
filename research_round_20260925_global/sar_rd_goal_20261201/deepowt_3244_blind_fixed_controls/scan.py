"""Lock, scan, and only then associate fixed controls on the public 3244 IW1/VH scene."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy

import numpy as np
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
fixed = runpy.run_path(str(ROOT/'deepowt_3244_fixed_native_response'/'contrast.py'))
geo, adm, meta = (fixed[k] for k in ('geo','admit','meta'))
old = runpy.run_path(str(ROOT/'norway_06685c_blind_OS_CFAR'/'detect.py'))
gate = runpy.run_path(str(ROOT/'baltic_44a7_group1_blind_water'/'study.py'))

NAME = 'S1B_IW_RAW__0SDV_20211214T220531_20211214T220558_030027_0395D6_3244'
CONCEPTS = {11:'G2981233065-ASF',14:'G2981231168-ASF'}
N = 64
STEP = 250
CAP = 32 << 20
RADII = (120,200,240)
WRONG = 16
UTM = Transformer.from_crs(6933,32650,always_xy=True)
GUARD = gate['GUARD']
PROTO = HERE/'PROTOCOL_ZH.md'


def digest(value):
    return sha256(json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def save(name, value):
    body = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n').encode()
    p = HERE/name
    if p.exists() and p.read_bytes()!=body:
        raise ValueError(f'Fixed output would change: {name}')
    if not p.exists():
        p.write_bytes(body)
    return sha256(body).hexdigest()


def water():
    from shapely.geometry import shape, box
    from shapely.ops import transform, unary_union
    import shapely
    src = fixed['src']
    body, rec = meta['public'](src.OCEAN_GIT, 10_200_000)
    assert rec['sha256']==src.OCEAN_SHA
    region = box(*map(float, adm['CASES']['3244']['bounds'].split(','))).buffer(.025)
    pieces = [shapely.make_valid(p).intersection(region) for u in json.loads(body)['features']
              if (p:=shape(u['geometry'])).envelope.intersects(region)]
    return transform(geo.equal_area,shapely.segmentize(unary_union(pieces),.01)).buffer(-350),rec


def by_cell(config, burst, cells):
    """Choose a legal 64-pulse exposure per 250 m cell from geometry alone."""
    if not len(cells):
        return {}
    h = burst['p']
    rank = h['rank']*h['pri']
    origin = geo.C/2*(rank+h['swst']+config['seconds'])
    spacing = geo.C/(2*config['fs'])
    chirp = round(h['tx_pulse_length']*config['fs'])
    end = burst['nc'] - chirp + 1
    paths = {}
    dtstep = 2*config['freq']/geo.C
    speed = old['LOS_SPEED'] * dtstep
    low, high = config['beam']
    corner_offsets = np.array([[0,0],[0,STEP],[STEP,0],[STEP,STEP]])
    for start,t in burst['reads']:
        mid = t.mean()
        paths[start] = ((start,t), float(mid), float(config['sweep']*(mid-burst['central'])))
    xy = cells[:,None,:]*STEP+corner_offsets
    xyz = geo.xyz(*geo.inverse(xy[:,:,0],xy[:,:,1]))
    result = {}
    for start,data in paths.items():
        (_,t),mid,command = data
        chosen = []
        for begin in range(0,len(xyz),3200):
            x = xyz[begin:begin+3200]
            _,q = geo.two_way(config['orbit'],x,np.array([mid-rank]))
            approx = q[:,:,0]-command
            hit = (approx.min(axis=1)>=low+.02) & (approx.max(axis=1)<=high-.02)
            chosen.extend(begin+np.flatnonzero(hit))
        if not chosen:
            continue
        dt = t-t.mean()
        for begin in range(0,len(chosen),384):
            selected = np.array(chosen[begin:begin+384],dtype=int)
            x = xyz[selected]
            leftpath,angles = geo.two_way(config['orbit'],x,t-rank)
            rightpath,_ = geo.two_way(config['orbit'],x,t-rank-h['swst'])
            beam = angles-config['sweep']*(t-burst['central'])
            both = (beam.min(axis=(1,2))>=low+.05)&(beam.max(axis=(1,2))<=high-.05)
            joined_low = (np.minimum(leftpath.min((1,2)),rightpath.min((1,2)))-origin)/spacing
            joined_high = (np.maximum(leftpath.max((1,2)),rightpath.max((1,2)))-origin)/spacing
            rlo = np.floor(joined_low).astype(int)-1
            rhi = np.ceil(joined_high).astype(int)+1
            fd = -dtstep*(leftpath@dt)/(dt@dt)
            flo = np.floor(((fd.min(axis=1)-speed)*h['pri']+.5)*N).astype(int)-1
            fhi = np.ceil(((fd.max(axis=1)+speed)*h['pri']+.5)*N).astype(int)+1
            valid = both & (rlo>=GUARD)&(rhi+GUARD<end)&(fhi-flo+1<N)
            scored = abs(beam.mean(axis=(1,2)))
            for offset in np.flatnonzero(valid):
                key = tuple(map(int,cells[selected[offset]]))
                priority = (float(scored[offset]),start)
                other = result.get(key)
                if other is None or priority<other[0]:
                    result[key] = (priority,tuple(int(a[offset]) for a in (rlo,rhi,flo,fhi)))
    return result


def plan_group(config, burst, area, footprint):
    cells = geo.grid(footprint,area,STEP)
    eligible = by_cell(config,burst,cells)
    by_start = defaultdict(list)
    for cell,((_,s),bounds) in sorted(eligible.items()):
        by_start[s].append((cell,bounds))
    indexes, inventory = fixed['listings'](burst)
    plans = {}
    used = set()
    omitted = 0
    h = burst['p']
    chirp = round(h['tx_pulse_length']*config['fs'])
    for start,rows in sorted(by_start.items()):
        ix = np.asarray([v for _,v in rows],dtype=int)
        left = int(ix[:,0].min())-GUARD
        right = int(ix[:,1].max())+GUARD+chirp-1
        assert right<burst['nc'] and start//burst['cy']==(start+N-1)//burst['cy']
        needed = {(start//burst['cy'],x) for x in range(left//burst['cx'],right//burst['cx']+1)}
        assert needed<=indexes.keys()
        if sum(indexes[r] for r in used|needed)>CAP:
            omitted += len(rows)
            continue
        plans[start] = (rows,left,right,needed)
        used |= needed
    scanned = {c:s for s,(rows,_,_,_) in plans.items() for c,_ in rows}
    assert len(scanned) + omitted == len(eligible) and used
    proof = dict(asf_ocean_full_cells=len(cells), physically_supported_before_budget=len(eligible),
                 omitted_cells_due_to_budget=omitted,supported_cells=len(scanned), ocean_km2=len(scanned)*.0625,
                 object_count=len(used),object_bytes=sum(indexes[i] for i in used),
                 object_plan_sha256=digest(sorted((a,b,indexes[a,b]) for a,b in used)),
                 support_and_rd_bounds_sha256=digest([(s,l) for s,(l,*_) in plans.items()]),
                 windows={s:len(x[0]) for s,x in plans.items()}, receipts=burst['receipts'], inventory=inventory)
    return dict(burst=burst, scan=plans, used=used, sizes=indexes, cells=scanned),proof


def rd_window(config, burst, start, left,right,objects,data):
    row = start%burst['cy']
    columns = np.concatenate([data[i][row:row+N] for i in sorted(objects)],axis=1)
    offset = min(c for _,c in objects)*burst['cx']
    iq = columns[:,left-offset:right-offset+1]
    assert iq.shape==(N,right-left+1) and np.isfinite(iq).all()
    p = burst['p']
    n = round(p['tx_pulse_length']*config['fs'])
    t = np.arange(n)/config['fs']
    chirp = np.exp(2j*np.pi*(p['tx_pulse_start_freq']*t+.5*p['tx_ramp_rate']*t*t))/np.sqrt(n)
    rc = fftconvolve(iq,chirp[None,::-1].conj(),axes=1,mode='valid')
    tested = [(0,0),(31,rc.shape[1]//2),(63,rc.shape[1]-1)]
    err = max(abs(rc[i,j]-np.vdot(chirp,iq[i,j:j+n])) for i,j in tested)/np.abs(rc).max()
    aligned = rc*np.hanning(N)[:,None]
    power = np.abs(np.fft.fftshift(np.fft.fft(aligned,axis=0,norm='ortho'),axes=0))**2
    norm = abs(power.sum()/np.sum(np.abs(aligned)**2)-1)
    assert max(err,norm)<1.e-6 and np.isfinite(power).all()
    return power, float(err), float(norm)


def scan_group(config,number,plan):
    burst = plan['burst']
    tiles, receipts = fixed['waveforms'](burst,plan['used'],plan['sizes'])
    alarms = {arm:[] for arm in ('original','same_frequency','wrong_frequency_16')}
    stats = {}
    for start,(cells,left,right,objects) in plan['scan'].items():
        power,correlation,parseval = rd_window(config,burst,start,left,right,objects,tiles)
        ix = np.asarray([v for _,v in cells],dtype=int)-np.array([left,left,0,0])
        assert np.all(ix[:,0]>=GUARD) and np.all(ix[:,1]+GUARD<power.shape[1])
        scores,peaks,opportunities = old['search_frame'](power,ix)
        found = 0
        windows = {}
        for (key,_),(a,b,lo,hi) in zip(cells,ix,strict=True):
            band = np.arange(lo,hi+1)%N
            region = scores[np.ix_(band,np.arange(a,b+1))]
            ir,jr = np.unravel_index(region.argmax(),region.shape)
            value = float(region[ir,jr]/old['multiplier'](int(region.size)))
            if value<=1:
                continue
            found += 1
            f,r = int(band[ir]),int(a+jr)
            xy = UTM.transform(*(np.asarray(key)*STEP+STEP/2))
            alert = (value,number,start,f,int(r+left),float(xy[0]),float(xy[1]))
            alarms['original'].append(alert)
            if (f,r) not in windows:
                windows[f,r] = (gate['agrees_with_controls'](power,f,r),
                                gate['agrees_with_controls'](power,(f+WRONG)%N,r))
            for arm,passes in zip(('same_frequency','wrong_frequency_16'),windows[f,r],strict=True):
                if passes:
                    alarms[arm].append(alert)
        stats[start] = dict(ground_cells=len(cells),native_opportunities=opportunities,local_maxima=peaks,
                            pre_dedup_core_alarms=found,correlation_error=correlation,parseval_error=parseval)
    return alarms,dict(objects=receipts,bytes=sum(r['bytes'] for r in receipts),windows=stats)


def check_truth(cache, opportunities, final, lock):
    assert sha256((HERE/'blind.json').read_bytes()).hexdigest()==lock
    geom = meta['registry'](cache)[NAME]
    refs, receipt = adm['labeled_events']({NAME:geom})
    qualified = {}
    for uid,point,publisher_test,start,stop in refs[NAME][0]:
        x,y = geo.equal_area(point.x,point.y)
        cell = (math.floor(x/STEP),math.floor(y/STEP))
        has = {}
        for g,scan in opportunities.items():
            offset = scan['cells'].get(cell)
            if offset is not None:
                has[g] = offset
        if has:
            qualified[uid] = (UTM.transform(x,y),publisher_test,has)
    def tally(alerts, strict_window, only_test):
        population = [(xy,group) for xy, test, group in qualified.values() if test or not only_test]
        d = np.full((len(population),len(alerts)),np.inf)
        for j,(_,g,s,_,_,e,n) in enumerate(alerts):
            for i,((a,b),group) in enumerate(population):
                if g in group and (group[g]==s or not strict_window):
                    d[i,j]=np.hypot(e-a,n-b)
        result = {}
        for radius in RADII:
            valid = d<=radius
            ii,jj = linear_sum_assignment(np.where(valid,d,1.e9))
            matched = valid[ii,jj]
            distances = d[ii[matched],jj[matched]]
            result[radius] = dict(matched=int(matched.sum()), median_distance_m=(None if len(distances)==0 else
                                 round(float(np.median(distances)),3)), alerts_unassociated=(None if only_test else
                                 len(alerts)-int(matched.sum())))
        return dict(eligible=len(population),alerts=len(alerts),radii_m=result)
    return dict(blind_sha256=lock, refs_in_complete_grid=len(qualified),candidate_expert_turbines=len(refs[NAME][0]),
                publisher_test_in_complete_grid=sum(q[1] for q in qualified.values()),
                arms={arm:dict(same_group=tally(z,False,False),same_group_and_window=tally(z,True,False),
                               publisher_test_same_group=tally(z,False,True)) for arm,z in final.items()},
                expert_receipts=receipt,whole_ocean_truth=False,application_score=False)


def run(cache, lock_only):
    with ThreadPoolExecutor(6) as p:
        calibration = p.submit(fixed['production'],NAME)
        footprints = p.submit(adm['asf_bursts'],NAME,adm['CASES']['3244']['bounds'])
        ocean = p.submit(water)
        bursts = {g:p.submit(fixed['group_headers'],NAME,g) for g in CONCEPTS}
        prod = calibration.result()
        geometries,cmr = footprints.result()
        ocean,water_receipt = ocean.result()
        raw = {g:x.result() for g,x in bursts.items()}
    args = {}
    outputs = {}
    for g,burst in raw.items():
        known, = [x for x in geometries if x['id']==CONCEPTS[g]]
        t0 = fixed['EPOCH'].timestamp()+burst['first']
        assert abs(known['first'].timestamp()-t0)<.002
        args[g],outputs[g] = plan_group(prod,burst,ocean,known['geom'])
    cells = set.union(*(set(z['cells']) for z in args.values()))
    assert all(o['object_bytes']<=CAP for o in outputs.values()) and len(cells)>0
    plan = dict(geometry=outputs,common_union_cells=len(cells),common_union_km2=len(cells)*.0625,
                overlap_cells=sum(len(a['cells']) for a in args.values())-len(cells),
                protocol_sha256=sha256(PROTO.read_bytes()).hexdigest(), source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                inherited_sha256={name:sha256(Path(m['__file__']).read_bytes()).hexdigest() for name,m in [('cfar',old),('gate',gate)]},
                catalogue=cmr,water=water_receipt,production=prod['receipts'],labels_read=0,echo_bytes=0)
    if lock_only:
        lock = save('prelock.json',plan)
        print('PRELOCK', lock, {g:(o['supported_cells'],o['object_count'],o['object_bytes']) for g,o in outputs.items()},flush=True)
        return
    frozen = (HERE/'prelock.json').read_bytes()
    locked = json.loads(frozen)
    for field in ('protocol_sha256','source_sha256','inherited_sha256','common_union_cells','common_union_km2','overlap_cells'):
        assert locked[field]==plan[field]
    keys = ('asf_ocean_full_cells','physically_supported_before_budget','omitted_cells_due_to_budget',
            'supported_cells','object_count','object_bytes','object_plan_sha256','support_and_rd_bounds_sha256','windows')
    for field in ('production','water'):
        assert locked[field]==plan[field]
    for number in outputs:
        live = json.loads(json.dumps(outputs[number]))
        assert all(locked['geometry'][str(number)][k]==live[k] for k in keys)
    scans = {g:scan_group(prod,g,opts) for g,opts in args.items()}
    alarms = {}
    counts = {}
    separate = {}
    for arm in scans[11][0]:
        alarms[arm],counts[arm] = old['dedup']([a for choices,_ in scans.values() for a in choices[arm]])
        chosen = alarms[arm]
        counts[arm]['alarms_sha256'] = digest(chosen)
        separate[arm] = {g:old['dedup'](arms[arm])[1] for g,(arms,_) in scans.items()}
    read = {g:y for g,(_,y) in scans.items()}
    assert all(v['bytes']==outputs[g]['object_bytes'] for g,v in read.items())
    blind = dict(prelock_sha256=sha256(frozen).hexdigest(),blind_arms=counts,per_group=separate,
                 ground_cells=len(cells),ocean_km2=len(cells)*.0625,read=read,
                 individual_locations_saved=False,expert_labels_read=0)
    stop = save('blind.json',blind)
    print('BLIND',stop,{a:s['final_blind_alerts'] for a,s in counts.items()},flush=True)
    verification = check_truth(cache,args,alarms,stop)
    accepted = save('association.json',verification)
    print('ASSOCIATION',accepted,verification['refs_in_complete_grid'],{a:s['same_group']['radii_m'] for a,s in verification['arms'].items()},flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('ordinary_catalogue_cache',type=Path)
    cli.add_argument('--lock-only',action='store_true')
    opts = cli.parse_args()
    run(opts.ordinary_catalogue_cache,opts.lock_only)
