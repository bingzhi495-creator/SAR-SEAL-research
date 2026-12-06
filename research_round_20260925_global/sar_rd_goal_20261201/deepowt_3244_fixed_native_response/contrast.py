"""Read fixed native public looks and compare registered turbine responses to equal-support controls."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import md5, sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
import sys
from zipfile import ZipFile

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.signal import fftconvolve
import zstandard

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'deepowt_older_iw_burst_admission'
admit = runpy.run_path(str(PREVIOUS / 'admit.py'))
meta = admit['deepowt']
sys.path.insert(0, str(HERE.parent / 'celtic_82c1_georeferenced_rd'))
import measure as geo
import public_inputs as src

C = geo.C
ORBIT = ('https://step.esa.int/auxdata/orbits/Sentinel-1/POEORB/S1B/2021/12/'
         'S1B_OPER_AUX_POEORB_OPOD_20220103T111605_V20211213T225942_20211215T005942.EOF.zip')
GRD = ('https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2021/12/14/IW/DV/'
       'S1B_IW_GRDH_1SDV_20211214T220535_20211214T220558_030027_0395D6_7B4C')
AUX = {
    'AUX_INS': ('S1B_AUX_INS_V20190514T090000_G20211103T112107', '2544e0b1-c4a7-4429-ab56-d8868dc5f8ec',
                225725, 'ba4513bce869a6b85cab4e5912aca59e'),
    'AUX_CAL': ('S1B_AUX_CAL_V20190514T090000_G20210104T140612', '3c8b7c8d-d3de-4381-a19d-7611fb8734b9',
                625139, '63ab4c33f71da79bcec6bcd901120b4d'),
}
EPOCH = datetime(2021, 12, 14, 22, 5, tzinfo=timezone.utc)
GPS_AT_EPOCH = (EPOCH - admit['GPS_EPOCH']).total_seconds() + 18
BURSTS = (11,14)
N = 64
MAX_ECHO = 12_580_778
HEADER_PREFIX = 3_550_000
OFFSETS = np.arange(-2,3)
CONTROLS = (-512, -384, -256, -128, 128, 256, 384, 512)
FIELDS = ('swath_number','range_decimation','samples_per_line','tx_pulse_length','tx_pulse_start_freq',
          'tx_ramp_rate','swst','rank','pri','rx_channel_id','instrument_configuration_id')


def read_xml(url, cap):
    body, proof = meta['public'](url, cap)
    return src.xml_bytes(body), proof


def read_aux(key):
    name, uuid, size, digest = AUX[key]
    b, proof = meta['public'](f'https://sar-mpc.eu/download/{uuid}/', size)
    assert len(b)==size and md5(b).hexdigest()==digest
    with ZipFile(BytesIO(b)) as z:
        f = z.getinfo(f'{name}.SAFE/data/s1b-{key.lower().replace("_", "-")}.xml')
        assert f.file_size < 6_000_000
        return src.xml_bytes(z.read(f)), proof


def orbit():
    body, proof = meta['public'](ORBIT, 1_200_000)
    with ZipFile(BytesIO(body)) as z:
        f = z.getinfo(ORBIT.rsplit('/',1)[-1].removesuffix('.zip'))
        assert f.file_size < 8_000_000
        root = src.xml_bytes(z.read(f))
    t, pos, speeds = [], [], []
    for row in root.findall('.//OSV'):
        stamp = admit['iso'](row.findtext('UTC').removeprefix('UTC='))
        assert stamp.utcoffset() is None
        secs = (stamp.replace(tzinfo=timezone.utc)-EPOCH).total_seconds()
        if abs(secs) <= 150:
            t.append(secs)
            pos.append([float(row.findtext(k)) for k in ('X','Y','Z')])
            speeds.append([float(row.findtext(k)) for k in ('VX','VY','VZ')])
    assert len(t)>=30 and np.all(np.diff(t)==10) and t[0]<0 and t[-1]>60
    return CubicHermiteSpline(t,pos,speeds,extrapolate=False), proof


def production(name):
    with ThreadPoolExecutor(5) as p:
        fm = p.submit(read_xml, GRD+'/manifest.safe', 30000)
        fg = p.submit(read_xml, GRD+'/annotation/iw-vh.xml', 1_700_000)
        fi = p.submit(read_aux,'AUX_INS')
        fc = p.submit(read_aux,'AUX_CAL')
        fo = p.submit(orbit)
        manifest, mr = fm.result()
        annotation, gr = fg.result()
        ins, ir = fi.result()
        cal, cr = fc.result()
        spline, orr = fo.result()
    lineage = {r.get('role'):r.get('name').rsplit('/',1)[-1].removesuffix('.SAFE')
               for r in manifest.findall('.//resource') if r.get('role') in {*AUX,'Level-0 Product'}}
    assert lineage == {'Level-0 Product': name, **{k:v[0] for k,v in AUX.items()}}
    a = annotation.find('adsHeader')
    assert tuple(a.findtext(k) for k in ('missionId','absoluteOrbitNumber','missionDataTakeId','polarisation')) == (
        'S1B','30027','234966','VH')
    d, = [v for v in annotation.findall('.//downlinkInformation') if v.findtext('swath')=='IW1']
    replica, = [v.find('referenceReplica') for v in annotation.findall('.//replicaInformation') if v.findtext('swath')=='IW1']
    b, = [v for v in ins.iter('internalCalibrationParams') if (v.findtext('swath'), v.findtext('polarisation'))==('IW1','VH')]
    beam, = [v.find('azimuthAntennaPattern') for v in cal.iter('calibrationParams')
             if (v.findtext('swath'), v.findtext('polarisation'))==('IW1','VH')]
    values = np.fromstring(beam.findtext('values'),sep=' ')
    inc = float(beam.findtext('azimuthAngleIncrement'))
    angle = (np.arange(len(values))-len(values)//2)*inc
    left,right = geo.crossings(angle,values,6)
    assert replica.findtext('chirpSource') == 'Nominal' and inc>0
    return dict(orbit=spline, freq=float(annotation.findtext('.//radarFrequency')),
                sweep=float(annotation.findtext('.//azimuthSteeringRate')),
                fs=float(d.findtext('downlinkValues/rangeDecimation/samplingFrequencyAfterDecimation')),
                seconds=float(ins.findtext('.//deltaTSuppr'))-float(replica.findtext('timeDelay'))-float(b.findtext('swstBias')),
                beam=(left,right), rank=int(d.findtext('downlinkValues/rank')),
                pri=float(d.findtext('downlinkValues/pri')), receipts=[mr,gr,ir,cr,orr])


def group_headers(name, number):
    path = f"{admit['family'](name)}/burst_{number}"
    root = f"{admit['HF']}/buckets/{admit['BUCKET']}/resolve/{path}"
    data, stamp = meta['public'](root+'/echo/zarr.json',4200)
    table = json.loads(data)
    assert table['data_type']=='complex64' and [v['name'] for v in table['codecs']]==['bytes','zstd']
    assert table['codecs'][0]['configuration']['endian']=='little'
    nr,nc = table['shape']
    cy,cx = table['chunk_grid']['configuration']['chunk_shape']
    blob, receipt = meta['public'](root+'/zarr.json', HEADER_PREFIX,
                                  params={'fixed_positive_response_prefix': HEADER_PREFIX},
                                  extra_headers={'Range':f'bytes=0-{HEADER_PREFIX-1}'})
    assert receipt['status']==206 and receipt['range'].startswith(f'bytes 0-{HEADER_PREFIX-1}/')
    packets = src.packets(blob,nr)
    p = packets[0]
    assert (p['swath_number'],p['range_decimation'],p['samples_per_line'])==(10,8,nc)
    reads = []
    for start in range((cy-N)//2,nr-N+1,cy):
        selected = packets[start:start+N]
        t = np.array([q['coarse_time']-GPS_AT_EPOCH+q['fine_time'] for q in selected])
        invariant = all(all(q[key]==p[key] for key in FIELDS) and q['signal_type_name']=='echo'
                        and q['sync_marker_valid'] and not q['error_flag'] and q['pri_count']==p['pri_count']+start+i
                        for i,q in enumerate(selected))
        if invariant and np.max(abs(np.diff(t)-p['pri']))<1/65536:
            reads.append((start,t))
    assert reads
    first = p['coarse_time']-GPS_AT_EPOCH+p['fine_time']
    central = first+(nr-1)*p['pri']/2
    return dict(path=path,root=root,nr=nr,nc=nc,cy=cy,cx=cx,first=first,central=central,p=p,reads=reads,
                receipts=[stamp,receipt])


def support(config, group, point):
    p = group['p']
    fs = config['fs']
    assert abs(fs-4*37.53472224e6*3/7)<1e-5 and p['rank']==config['rank'] and abs(p['pri']-config['pri'])<1e-12
    n = round(fs*p['tx_pulse_length'])
    rank = p['rank']*p['pri']
    origin = C/2*(rank+p['swst']+config['seconds'])
    target = geo.xyz(point.x,point.y)
    eligible = []
    for start,t in group['reads']:
        distance, angle = geo.two_way(config['orbit'],target,t-rank)
        bearing = angle-config['sweep']*(t-group['central'])
        left,right = config['beam']
        ix = (distance-origin)/(C/(2*fs))
        if (bearing.min()>=left and bearing.max()<=right and
                ix.min()-max(CONTROLS)-max(OFFSETS)>=1 and
                ix.max()+max(CONTROLS)+max(OFFSETS)+n+2<group['nc']):
            # Retain complete 64-pulse aperture, choose closest boresight without accessing any echo.
            score = abs(float(np.mean(bearing)))
            eligible.append((score,start,ix,distance))
    if not eligible:
        return None
    _,start,ix,distance = min(eligible,key=lambda z:(z[0],z[1]))
    return dict(start=start, ranges=ix, distance=distance, chirp_length=n)


def exclusion_bins(config, group, evaluation, points):
    initial = group['p']
    rank = initial['rank']*initial['pri']
    origin = C/2*(rank+initial['swst']+config['seconds'])
    xyz = geo.xyz(np.array([p.x for p in points]),np.array([p.y for p in points]))
    starts = {event['start'] for event in evaluation}
    return {s:(geo.two_way(config['orbit'],xyz,t-rank)[0]-origin)/(C/(2*config['fs']))
            for s,t in group['reads'] if s in starts}


def relative_objects(group, evaluation):
    needed = set()
    for item in evaluation:
        start,ix,n = item['start'],item['ranges'],item['chirp_length']
        a = int(np.floor(ix.min())) + min(CONTROLS) + min(OFFSETS)
        b = int(np.floor(ix.max())) + max(CONTROLS) + max(OFFSETS) + n + 1
        assert start//group['cy'] == (start+N-1)//group['cy']
        needed.update((start//group['cy'],x) for x in range(a//group['cx'],b//group['cx']+1))
    return needed


def listings(group):
    head = group['path']+'/echo/c'
    rows, proof = admit['list_paths'](head, 130000, recursive=True)
    return {tuple(map(int,v['path'][len(head)+1:].split('/'))):v['size'] for v in rows}, proof


def waveforms(group, needed, sizes):
    def fetch(idx):
        y,x = idx
        msg, receipt = meta['public'](f"{group['root']}/echo/c/{y}/{x}",sizes[idx])
        if len(msg)!=sizes[idx]:
            raise ValueError('Wrong compressed size for a locked public object')
        count = group['cy']*group['cx']*8
        decoded = zstandard.ZstdDecompressor().decompress(msg,max_output_size=count)
        if len(decoded)!=count:
            raise ValueError('Wrong decoded size for a locked public object')
        out = np.frombuffer(decoded,dtype='<c8').reshape(group['cy'],group['cx'])
        assert np.isfinite(out).all()
        return idx,out,receipt
    with ThreadPoolExecutor(5) as p:
        rows = list(p.map(fetch,sorted(needed)))
    chunks = {key:tile for key,tile,_ in rows}
    assert any(np.any(v.real) and np.any(v.imag) for v in chunks.values())
    return chunks,[proof for _,_,proof in rows]


def diagnostics(config, group, events, chunks, excluded):
    by_start = defaultdict(list)
    for event in events:
        by_start[event['start']].append(event)
    contrast = defaultdict(list)
    sign_sensitivity = []
    mask_counts = []
    p = group['p']
    for start,items in by_start.items():
        n = items[0]['chirp_length']
        yc = start//group['cy']
        row = start%group['cy']
        tt = np.arange(n)/config['fs']
        chirp = np.exp(2j*np.pi*(p['tx_pulse_start_freq']*tt+.5*p['tx_ramp_rate']*tt**2))/np.sqrt(n)
        columns = sorted(x for y,x in chunks if y==yc)
        groups = np.split(columns,np.where(np.diff(columns)>1)[0]+1)
        rd = [(part[0]*group['cx'], fftconvolve(np.concatenate([chunks[yc,x][row:row+N] for x in part],axis=1),
                                                chirp[None,::-1].conj(),axes=1,mode='valid')) for part in groups]
        for event in items:
            ix = event['ranges']
            # Controls share the phase law and exact fractional-range resampling support.
            masks = [delta for delta in CONTROLS if all(abs(float(np.median(ix+delta-other)))>10
                                                        for other in excluded[start])]
            mask_counts.append(len(masks))
            if not masks:
                continue
            ix = ix[:,None]+np.array([0,*masks])[None,:]
            all_ix = ix[:,:,None]+OFFSETS[None,None,:]
            ticks = np.floor(all_ix).astype(int)
            mix = all_ix-ticks
            interpolated = np.zeros(all_ix.shape,dtype=complex)
            assigned = np.zeros(all_ix.shape,dtype=bool)
            for lo,signal in rd:
                rows,windows,cols = np.nonzero((ticks>=lo) & (ticks+1<lo+signal.shape[1]))
                bins = ticks[rows,windows,cols]-lo
                a = mix[rows,windows,cols]
                interpolated[rows,windows,cols] = (1-a)*signal[rows,bins]+a*signal[rows,bins+1]
                assigned[rows,windows,cols] = True
            assert assigned.all()
            d = event['distance']-event['distance'][N//2]
            phase = np.exp(4j*np.pi*config['freq']*d/C)[:,None,None]
            def reduce(sl,z):
                weights = np.hanning(len(phase[sl]))[:,None,None]
                x = np.abs(np.sum(interpolated[sl]*z[sl]*weights,axis=0))**2
                levels = np.max(x,axis=1)
                return float(10*np.log10(max(levels[0],1e-30)/max(float(np.median(levels[1:])),1e-30)))
            measurements = [reduce(slice(None),phase),reduce(slice(0,N//2),phase),reduce(slice(N//2,None),phase)]
            contrast['publisher_test' if event['test'] else 'publisher_train'].append(measurements)
            contrast['all'].append(measurements)
            sign_sensitivity.append(reduce(slice(None),phase.conj()))
    def summary(values):
        if not values:
            return dict(n=0)
        x = np.array(values)
        return dict(n=len(x), median_db=np.round(np.median(x,axis=0),3).tolist(),
                    counts_positive=np.sum(x>0,axis=0).tolist(), both_halves_positive=int(np.sum(np.all(x[:,1:]>0,axis=1))))
    return dict(contrast_db={name:summary(contrast[name]) for name in ('all','publisher_train','publisher_test')},
                reversed_phase_full_median_db=None if not sign_sensitivity else round(float(np.median(sign_sensitivity)),3),
                retained_control_counts=Counter(mask_counts),
                look_metric_order=['full_64','first_half_32','second_half_32'])


def run(cache, request_echo):
    index = json.loads((PREVIOUS/'result_3244_CAB1.json').read_bytes())['cases']['3244']
    name = index['raw_product']
    reg = meta['registry'](cache)
    with ThreadPoolExecutor(5) as p:
        fp = p.submit(production,name)
        fa = p.submit(admit['asf_bursts'],name,admit['CASES']['3244']['bounds'])
        fe = p.submit(admit['labeled_events'],{name:reg[name]})
        fg = {k:p.submit(group_headers,name,k) for k in BURSTS}
        config = fp.result()
        asf, asf_proof = fa.result()
        references, event_proof = fe.result()
        raw = {k:v.result() for k,v in fg.items()}
    details = {}
    read_plans = {}
    for number,group in raw.items():
        prior, = [v for v in index['groups'] if v['group']==number]
        focused, = [v for v in asf if v['id']==prior['official_concept']]
        possible = [(pt,test) for _,pt,test,_,_ in references[name][0] if focused['geom'].covers(pt)]
        assert len(possible)==prior['expert_events']
        result = []
        for point,test in possible:
            route = support(config,group,point)
            if route:
                result.append(route | {'test':test})
        needed = relative_objects(group,result)
        sizes, inventory = listings(group)
        assert needed<=sizes.keys()
        byte_count = sum(sizes[k] for k in needed)
        read_plans[number] = (group,result,needed,sizes,[p for p,_ in possible])
        details[number] = dict(footprint_expert_events=len(possible), physical_windows=len(result),
                               test_windows=sum(v['test'] for v in result), available_clean_candidate_windows=len(group['reads']),
                               metadata_receipts=group['receipts'], inventory=inventory, echo_objects=len(needed), echo_bytes=byte_count,
                               echo_inventory_sha256=sha256(json.dumps(sorted((i,j,sizes[i,j]) for i,j in needed)).encode()).hexdigest())
    total = sum(v['echo_bytes'] for v in details.values())
    summary = dict(geometry=details, production_receipts=config['receipts'], catalogue_receipt=asf_proof,
                   expert_metadata=event_proof, echo_bytes=0, echo_budget=MAX_ECHO, planned_total_bytes=total,
                   meets_fixed_budget=0<total<=MAX_ECHO, coordinates_persisted=False,
                   protocol_sha256=sha256((HERE/'PROTOCOL_ZH.md').read_bytes()).hexdigest())
    if not request_echo:
        return summary
    locked = json.loads((HERE/'metadata_plan.json').read_bytes())
    signatures = lambda report: {g:{k:x[k] for k in ('footprint_expert_events','physical_windows','test_windows',
                                                     'available_clean_candidate_windows','echo_objects','echo_bytes',
                                                     'echo_inventory_sha256')}
                                for g,x in report['geometry'].items()}
    assert (locked['meets_fixed_budget'] and locked['protocol_sha256']==summary['protocol_sha256'] and
            signatures(locked)==signatures(json.loads(json.dumps(summary))))
    assert 0<total<=MAX_ECHO
    for number,(group,items,needed,sizes,points) in read_plans.items():
        if not needed:
            continue
        excluded = exclusion_bins(config,group,items,points)
        data, receipts = waveforms(group,needed,sizes)
        details[number]['response'] = diagnostics(config,group,items,data,excluded)
        details[number]['echo_range_receipts'] = receipts
        summary['echo_bytes'] += sum(r['bytes'] for r in receipts)
    summary['native_application_scoring_performed'] = False
    return summary


def main():
    a = ArgumentParser(description=__doc__)
    a.add_argument('catalogue_cache',type=Path)
    a.add_argument('--read-echo',action='store_true')
    opt = a.parse_args()
    result = run(opt.catalogue_cache,opt.read_echo)
    (HERE/('result.json' if opt.read_echo else 'metadata_plan.json')).write_text(
        json.dumps(result, indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print({k:(v['physical_windows'],v['echo_objects'],v['echo_bytes']) for k,v in result['geometry'].items()},flush=True)

if __name__=='__main__':
    main()
