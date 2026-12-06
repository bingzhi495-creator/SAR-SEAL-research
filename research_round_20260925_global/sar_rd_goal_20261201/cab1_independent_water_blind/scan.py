"""Independent ordinary CAB1 public blind water scan with the inherited fixed arms."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import md5, sha256
from io import BytesIO
import json
import math
from pathlib import Path
import runpy
from types import FunctionType
from zipfile import ZipFile

import numpy as np
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment
from shapely.geometry import box, shape
from shapely.ops import transform, unary_union
import shapely

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / 'deepowt_3244_blind_fixed_controls' / 'scan.py'
blind = runpy.run_path(str(PARENT))
fixed, geo, adm, meta, inherited = (blind[k] for k in ('fixed','geo','adm','meta','old'))

NAME = 'S1B_IW_RAW__0SDV_20201227T060640_20201227T060713_024884_02F5F6_CAB1'
CONCEPT = 'G3010960041-ASF'
GROUP = 13
EPOCH = datetime(2020,12,27,6,6,tzinfo=timezone.utc)
ORBIT = ('https://step.esa.int/auxdata/orbits/Sentinel-1/POEORB/S1B/2020/12/'
         'S1B_OPER_AUX_POEORB_OPOD_20210318T184654_V20201226T225942_20201228T005942.EOF.zip')
GRD = ('https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2020/12/27/IW/DV/'
       'S1B_IW_GRDH_1SDV_20201227T060644_20201227T060709_024884_02F5F6_CB2C')
AUX = {'AUX_INS': ('S1B_AUX_INS_V20160422T000000_G20190130T102942', '7d98c325-39cc-4950-b237-1c3a08071a9f',
                   48084, 'c785626b64f12583fe3264addb18deb3'),
       'AUX_CAL': ('S1B_AUX_CAL_V20160422T000000_G20201215T123756', '69a74d9c-14da-48c4-8680-fce869685241',
                   624869, '648a89047487c71fd7a4b3aa7239db2f')}
LOCAL = Transformer.from_crs(6933,32631,always_xy=True)
SCAN = FunctionType(blind['scan_group'].__code__, blind['scan_group'].__globals__ | {'UTM':LOCAL})
N = blind['N']
STEP = blind['STEP']
RADII = blind['RADII']
HEADER_BYTES = 3_530_000


def digest_file(path):
    return sha256(path.read_bytes()).hexdigest()


def save(name, content):
    target = HERE/name
    raw = (json.dumps(content,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if target.exists() and target.read_bytes()!=raw:
        raise ValueError(f'Locked result differs: {name}')
    if not target.exists():
        target.write_bytes(raw)
    return sha256(raw).hexdigest()


def cfg():
    orbit = FunctionType(fixed['orbit'].__code__, fixed['orbit'].__globals__ | {'EPOCH':EPOCH,'ORBIT':ORBIT})
    aux = FunctionType(fixed['read_aux'].__code__, fixed['read_aux'].__globals__ | {'AUX':AUX})
    with ThreadPoolExecutor(5) as p:
        a = p.submit(fixed['read_xml'],GRD+'/annotation/iw-vh.xml',1_900_000)
        m = p.submit(fixed['read_xml'],GRD+'/manifest.safe',30_000)
        i = p.submit(aux,'AUX_INS')
        c = p.submit(aux,'AUX_CAL')
        o = p.submit(orbit)
        annot,ar = a.result()
        manifest,mr = m.result()
        ins,ir = i.result()
        cal,cr = c.result()
        spline,orr = o.result()
    exact = {r.get('role'):r.get('name').rsplit('/',1)[-1].removesuffix('.SAFE')
             for r in manifest.findall('.//resource') if r.get('role') in {*AUX,'Level-0 Product'}}
    assert exact == {'Level-0 Product':NAME,**{k:v[0] for k,v in AUX.items()}}
    hdr = annot.find('adsHeader')
    assert tuple(hdr.findtext(k) for k in ('missionId','absoluteOrbitNumber','missionDataTakeId','polarisation')) == (
        'S1B','24884','194038','VH')
    d, = [v for v in annot.findall('.//downlinkInformation') if v.findtext('swath')=='IW3']
    replica, = [v.find('referenceReplica') for v in annot.findall('.//replicaInformation') if v.findtext('swath')=='IW3']
    b, = [v for v in ins.iter('internalCalibrationParams') if (v.findtext('swath'), v.findtext('polarisation'))==('IW3','VH')]
    beam, = [v.find('azimuthAntennaPattern') for v in cal.iter('calibrationParams')
             if (v.findtext('swath'), v.findtext('polarisation'))==('IW3','VH')]
    values = np.fromstring(beam.findtext('values'),sep=' ')
    inc = float(beam.findtext('azimuthAngleIncrement'))
    axis = (np.arange(len(values))-len(values)//2)*inc
    assert replica.findtext('chirpSource')=='Nominal' and inc>0
    return dict(orbit=spline, freq=float(annot.findtext('.//radarFrequency')),
                sweep=float(annot.findtext('.//azimuthSteeringRate')),
                fs=float(d.findtext('downlinkValues/rangeDecimation/samplingFrequencyAfterDecimation')),
                seconds=float(ins.findtext('.//deltaTSuppr'))-float(replica.findtext('timeDelay'))-float(b.findtext('swstBias')),
                beam=geo.crossings(axis,values,6),rank=int(d.findtext('downlinkValues/rank')),
                pri=float(d.findtext('downlinkValues/pri')),receipts=[mr,ar,ir,cr,orr])


def headers():
    path = f"{adm['family'](NAME)}/burst_{GROUP}"
    root = f"{adm['HF']}/buckets/{adm['BUCKET']}/resolve/{path}"
    body, stamp = meta['public'](root+'/echo/zarr.json',4200)
    arr = json.loads(body)
    assert arr['data_type']=='complex64' and [v['name'] for v in arr['codecs']]==['bytes','zstd']
    assert arr['codecs'][0]['configuration']['endian']=='little'
    nr,nc = arr['shape']
    cy,cx = arr['chunk_grid']['configuration']['chunk_shape']
    buf, receipt = meta['public'](root+'/zarr.json', HEADER_BYTES,params={'water_fixed_prefix':HEADER_BYTES},
                                 extra_headers={'Range':f'bytes=0-{HEADER_BYTES-1}'})
    assert receipt['status']==206 and receipt['range'].startswith(f'bytes 0-{HEADER_BYTES-1}/')
    packets = fixed['src'].packets(buf,nr)
    start = packets[0]
    assert (start['swath_number'],start['range_decimation'],start['samples_per_line'])==(12,9,nc)
    epoch_offset = (EPOCH-adm['GPS_EPOCH']).total_seconds()+18
    def t(p):
        return p['coarse_time']-epoch_offset+p['fine_time']
    reads = []
    for s in range((cy-N)//2,nr-N+1,cy):
        part = packets[s:s+N]
        times = np.array([t(p) for p in part])
        good = all(all(m[k]==start[k] for k in fixed['FIELDS']) and m['sync_marker_valid']
                   and not m['error_flag'] and m['signal_type_name']=='echo' and
                   m['pri_count']==start['pri_count']+s+i for i,m in enumerate(part))
        if good and np.max(abs(np.diff(times)-start['pri']))<1/65536:
            reads.append((s,times))
    assert reads
    first = t(start)
    return dict(path=path,root=root,nr=nr,nc=nc,cy=cy,cx=cx,first=first,central=first+(nr-1)*start['pri']/2,
                p=start,reads=reads,receipts=[stamp,receipt])


def ocean_map():
    src = fixed['src']
    blob, rec = meta['public'](src.OCEAN_GIT,10_200_000)
    assert rec['sha256']==src.OCEAN_SHA
    area = box(*map(float,adm['CASES']['CAB1']['bounds'].split(','))).buffer(.025)
    parts = [shapely.make_valid(z).intersection(area) for item in json.loads(blob)['features']
             if (z:=shape(item['geometry'])).envelope.intersects(area)]
    return transform(geo.equal_area,shapely.segmentize(unary_union(parts),.01)).buffer(-350),rec


def associate(cache, plan, alarms, blind_hash):
    assert digest_file(HERE/'blind.json')==blind_hash
    domain = meta['registry'](cache)[NAME]
    root, receipt = adm['labeled_events']({NAME:domain})
    refs = []
    for _,point,_,_,_ in root[NAME][0]:
        east,north = geo.equal_area(point.x,point.y)
        cell = (math.floor(east/STEP),math.floor(north/STEP))
        if cell in plan['cells']:
            refs.append((LOCAL.transform(east,north),plan['cells'][cell]))
    def proximity(d):
        counts = {}
        for radius in RADII:
            possible = d<=radius
            ii,jj = linear_sum_assignment(np.where(possible,d,1e9))
            counts[radius] = dict(water_points_near_alert=int(possible[ii,jj].sum()),
                                  distinct_alerts_near_any_station=int(np.count_nonzero(possible.any(axis=0))))
        return counts
    arms = {}
    for arm, entries in alarms.items():
        dist = np.full((len(refs),len(entries)),np.inf)
        registered = np.full_like(dist,np.inf)
        for ix,((e,n),s) in enumerate(refs):
            for j,(_,_,row,_,_,x,y) in enumerate(entries):
                d = np.hypot(e-x,n-y)
                dist[ix,j] = d
                if s==row:
                    registered[ix,j] = d
        arms[arm] = dict(alerts=len(entries),same_group=proximity(dist),same_group_and_window=proximity(registered))
    return dict(blind_sha256=blind_hash,expert_water_references=len(root[NAME][0]),eligible_water_points=len(refs),
                arm_proximity=arms,expert_receipts=receipt,absolute_false_alarm_truth=False,scoring=False)


def run(cache, prelock_only):
    with ThreadPoolExecutor(4) as p:
        conf = p.submit(cfg)
        clock = p.submit(headers)
        geom = p.submit(adm['asf_bursts'],NAME,adm['CASES']['CAB1']['bounds'])
        water = p.submit(ocean_map)
        config = conf.result()
        burst = clock.result()
        geoms, cmr = geom.result()
        ocean, water_receipt = water.result()
    foot, = [x for x in geoms if x['id']==CONCEPT]
    diff = abs(foot['first'].timestamp()-EPOCH.timestamp()-burst['first'])
    assert diff<.002 and burst['p']['rank']==config['rank'] and abs(burst['p']['pri']-config['pri'])<1e-12
    assert abs(config['fs']-4*37.53472224e6*5/16)<1e-5
    windowed,proof = blind['plan_group'](config,burst,ocean,foot['geom'])
    plan = dict(scene=NAME,swath='IW3/VH',group=GROUP,asf_concept=CONCEPT,source_sha256=digest_file(Path(__file__)),
                protocol_sha256=digest_file(HERE/'PROTOCOL_ZH.md'),inherited_scan_sha256=digest_file(PARENT),
                geometry=proof,asf_time_delta_ms=round(diff*1e3,5),water_receipt=water_receipt,
                cmr_receipt=cmr,production_receipts=config['receipts'],echo_bytes=0,wet_reference_positions_read=0)
    if prelock_only:
        h = save('prelock.json',plan)
        print('PRELOCK',h,{k:proof[k] for k in ('supported_cells','ocean_km2','object_count','object_bytes')},flush=True)
        return
    locked = json.loads((HERE/'prelock.json').read_bytes())
    for field in ('scene','group','asf_concept','source_sha256','protocol_sha256','inherited_scan_sha256','asf_time_delta_ms',
                  'water_receipt','production_receipts'):
        assert locked[field]==plan[field]
    live = json.loads(json.dumps(proof))
    assert all(locked['geometry'][k]==v for k,v in live.items() if k not in ('inventory','receipts'))
    raw, result = SCAN(config,GROUP,windowed)
    arms = {}
    final = {}
    for arm,alerts in raw.items():
        final[arm],arms[arm] = inherited['dedup'](alerts)
        arms[arm]['alarm_list_sha256']=blind['digest'](final[arm])
    assert result['bytes']==proof['object_bytes']
    r = dict(prelock_sha256=digest_file(HERE/'prelock.json'),blind_arms=arms,readout=result,
             ocean_km2=proof['ocean_km2'],supported_cells=proof['supported_cells'],reference_positions_read=0,
             alarm_positions_retained=False)
    lock = save('blind.json',r)
    print('BLIND',lock,{k:v['final_blind_alerts'] for k,v in arms.items()},flush=True)
    v=associate(cache,windowed,final,lock)
    print('ASSOCIATED',save('association.json',v),v['eligible_water_points'],v['arm_proximity'],flush=True)


if __name__=='__main__':
    a = ArgumentParser(description=__doc__)
    a.add_argument('public_catalogue_cache',type=Path)
    a.add_argument('--prelock-only',action='store_true')
    p=a.parse_args()
    run(p.public_catalogue_cache,p.prelock_only)
