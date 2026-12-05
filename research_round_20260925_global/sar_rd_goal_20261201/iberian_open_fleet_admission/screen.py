"""Read public Spanish and UK shipborne navigation windows without keeping individual reports."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re

import requests
from pyproj import Transformer
from shapely.geometry import Point, Polygon
from shapely.ops import transform, unary_union


CMR = 'https://cmr.earthdata.nasa.gov/search/granules.json'
ARCHIVE = 'https://datahub.utm.csic.es/serie/'
SCRIPT = 'https://data.utm.csic.es/vesselhub/js/search.js'
CE = 'https://data-api.cefas.co.uk/api/recordsets/13196/data'
HF = 'https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/'
SPANISH = (
    'S1B_IW_RAW__0SDV_20200516T063405_20200516T063437_021603_02902E_F2A8',
    'S1A_IW_RAW__0SDV_20231218T061015_20231218T061047_051705_063E85_EC7F',
    'S1C_IW_RAW__0SDV_20250505T180145_20250505T180218_002199_004AB4_1F23',
)
ENGLISH = (
    'S1B_IW_RAW__0SDV_20201227T060640_20201227T060713_024884_02F5F6_CAB1',
    'S1A_IW_RAW__0SDV_20240713T182326_20240713T182358_054746_06AA71_D3C7',
)
GROUPS = {'G3522283249-ASF': 5, 'G3522283156-ASF': 8}
PROJECT = Transformer.from_crs(4326,3035,always_xy=True).transform


def read(url, cap, *, params=None, span=None):
    headers = {'Accept-Encoding':'identity'}
    if span:
        headers['Range'] = f'bytes={span[0]}-{span[1]}'
    with requests.get(url,params=params,headers=headers,stream=True,timeout=(7,18),auth=lambda r:r) as r:
        source_url = requests.Request('GET',url,params=params).prepare().url
        proof = dict(url=source_url, http=r.status_code, bytes=0, range=r.headers.get('Content-Range'))
        if r.status_code == 404:
            return b'',proof
        r.raise_for_status()
        if span and (r.status_code != 206 or not re.fullmatch(fr'bytes {span[0]}-{span[1]}/\d+',proof['range'] or '')):
            raise ValueError('Official source did not honor a bounded byte read')
        b = r.raw.read(cap+1, decode_content=True)
    if len(b) > cap or (span and len(b)!=span[1]-span[0]+1):
        raise ValueError('Public source exceeded byte cap or returned a truncated interval')
    return b,dict(proof,bytes=len(b),sha256=sha256(b).hexdigest())


def as_json(url, cap, params=None):
    raw, proof = read(url,cap,params=params)
    return json.loads(raw),proof


def utc(text):
    return datetime.fromisoformat(text.replace('Z','+00:00'))


def polygon(item):
    return unary_union([Polygon([(coords[i+1],coords[i]) for i in range(0,len(coords),2)])
                        for group in item['polygons'] for p in group for coords in [list(map(float,p.split()))]])


def catalogue():
    names = SPANISH+ENGLISH
    q=[('provider','ASF'),('page_size',30),*[('producer_granule_id[]',name) for name in names]]
    data,receipt=as_json(CMR,100_000,q)
    found={}
    for x in data['feed']['entry']:
        name=x['producer_granule_id']
        found.setdefault(name,[]).append(x)
    if set(found)!=set(names):
        raise ValueError('CMR did not resolve each exact published raw identity')
    out={}
    for name,records in found.items():
        row=records[0]
        shape=polygon(row)
        if not shape.is_valid or not all(shape.equals(polygon(i)) for i in records):
            raise ValueError('Exact CMR RAW duplicate geometries differ')
        out[name]=dict(ids=[r['id'] for r in records],start=utc(row['time_start']),end=utc(row['time_end']),shape=shape)
    item,g_proof=as_json(CMR,60_000,[('collection_concept_id','C2709161906-ASF'),*[('concept_id[]',key) for key in GROUPS]])
    by_group={GROUPS[r['id']]: (utc(r['time_start']),utc(r['time_end']),polygon(r)) for r in item['feed']['entry']}
    if set(by_group)!=set(GROUPS.values()):
        raise ValueError('Expected two registered Valencia IW3 burst footprints')
    return out,by_group,receipt,g_proof


def near(t,start,end):
    return max((start-t).total_seconds(),(t-end).total_seconds(),0)


def evaluate(points, scene, groups):
    bounds=(scene['start'],scene['end'])
    shape=scene['shape']
    clipped=[(t,p) for t,p in points if near(t,*bounds)<=180]
    start,end=bounds
    geographic=[(t,p) for t,p in clipped if shape.covers(p)]
    before=[t for t,p in geographic if start-timedelta(seconds=30)<=t<start]
    after=[t for t,p in geographic if end<t<=end+timedelta(seconds=30)]
    around={r:dict(nav_epochs=sum(near(t,*bounds)<=r for t,p in clipped),
                   same_epochs_in_raw_polygon=sum(near(t,*bounds)<=r for t,p in geographic)) for r in (0,30,180)}
    metric=transform(PROJECT,shape)
    low_distance=min((metric.distance(transform(PROJECT,p)) for _,p in clipped),default=None)
    group_counts={g:sum(t0<=t<=t1 and gpoly.covers(p) and shape.covers(p) for t,p in clipped)
                  for g,(t0,t1,gpoly) in groups.items()}
    return dict(by_seconds_padding=around, groups_exact_utc_and_spatial=group_counts,
                mother_bracket_both_sides_30s=bool(before and after),
                closest_in_window_to_mother_polygon_km=None if low_distance is None else round(low_distance/1000,3))


def nav(data, day, *, complete=False):
    records=[]
    lines=data.decode('utf-8-sig').split('\n')
    for row in csv.reader(lines if complete else lines[1:-1]):
        if len(row)<5 or not row[0].endswith('NAV') or row[1]!=day:
            continue
        try:
            t=datetime.strptime(row[1]+row[2],'%Y%m%d%H%M%S').replace(tzinfo=timezone.utc)
            p=Point(float(row[3]),float(row[4]))
        except ValueError:
            continue
        if -180<=p.x<=180 and -90<=p.y<=90:
            records.append((t,p))
    if any(a[0]>b[0] for a,b in zip(records,records[1:])):
        raise ValueError('UTC records moved backward inside the sampled archive slice')
    return records


def spanish(vessel, scene, groups):
    day=scene['start'].strftime('%Y%m%d')
    url=f'{ARCHIVE}{vessel}/NAV/{day}'
    _,head=read(url,128,span=(0,127))
    if head['http']==404:
        return dict(file_status='published_daily_object_not_found',receipts=[head])
    size=int(head['range'].split('/')[-1])
    receipts=[head]
    if size<=220_000:
        data,proof=read(url,size,span=(0,size-1))
        pts=nav(data,day,complete=True)
        receipts.append(proof)
        return dict(file_status='complete_daily_object',total_object_bytes=size,valid_daily_epochs=len({t for t,_ in pts}),
                    available=bool(pts), earliest_utc=pts[0][0].isoformat() if pts else None,
                    latest_utc=pts[-1][0].isoformat() if pts else None, search=evaluate(pts,scene,groups), receipts=receipts)
    start,end=scene['start']-timedelta(seconds=180),scene['end']+timedelta(seconds=180)

    def probe(low,high):
        value,proof=read(url,high-low+1,span=(low,high))
        if int(proof['range'].split('/')[-1])!=size:
            raise ValueError('Official file changed while reading the window')
        receipts.append(proof)
        return nav(value,day)

    lo=0
    hi=size-1
    while hi-lo>4096:
        mid=(lo+hi)//2
        pts=probe(mid,min(mid+1023,size-1))
        if not pts:
            raise ValueError('Missing valid datagrams in the bisection byte block')
        if pts[0][0]<start:
            lo=mid
        else:
            hi=mid
    left=max(0,lo-4096)
    right=min(size-1,hi+75_000)
    pts=probe(left,right)
    bounded=bool(pts) and (left==0 or pts[0][0]<=start) and (right==size-1 or pts[-1][0]>=end)
    return dict(file_status='bounded_epoch_window' if bounded else 'bounded_bytes_epoch_window_incomplete',
                total_object_bytes=size,available=bounded, earliest_utc=pts[0][0].isoformat() if pts else None,
                latest_utc=pts[-1][0].isoformat() if pts else None,
                search=evaluate(list(dict((t,p) for t,p in pts).items()),scene,groups) if bounded else None,
                receipts=receipts)


def cefas(scene):
    start,end=scene['start']-timedelta(seconds=180),scene['end']+timedelta(seconds=180)
    receipts={}
    cap=128
    def page(n):
        x,r=as_json(CE,55_000,{'orderBy':'datetime','resultsPerPage':cap,'page':n})
        rows=x['items']
        ts=[utc(a['datetime']) for a in rows]
        if any(a>b for a,b in zip(ts,ts[1:])) or not ts or x['currentPage']!=n:
            raise ValueError('Cefas did not return expected UTC-ordered page')
        receipts[n]=dict(r,earliest_utc=ts[0].isoformat(),latest_utc=ts[-1].isoformat())
        return rows,ts,x['totalPages'],x['totalItems']
    rows,ts,hi,total=page(1)
    lo=1
    while hi-lo>1:
        mid=(lo+hi)//2
        _,ts,_,n0=page(mid)
        if n0!=total:
            raise ValueError('Cefas ordered archive changed while querying')
        if ts[-1]<start:
            lo=mid
        else:
            hi=mid
    selected={}
    for n in range(max(1,hi-1),hi+5):
        rows,ts,last,n0=page(n)
        for row,t in zip(rows,ts):
            if start<=t<=end and row['lat'] is not None and row['lon'] is not None:
                p=Point(float(row['lon']),float(row['lat']))
                if -180<=p.x<=180 and -90<=p.y<=90:
                    selected[t]=p
        if ts[-1]>end or n==last:
            break
    return dict(public_parameter_rows=total,read_pages=len(receipts),bound_reached=ts[-1]>end or n==last,
                search=evaluate(sorted(selected.items()),scene,{}),receipts=receipts)


def hf_baseline(name):
    sat,_,_,_,pol,start,end,orbit,track,_=name.split('_')
    if pol[-1]!='V':
        raise ValueError('Only documented vertical-polarization VH source was requested')
    stem=f'{sat}-iw-raw-s-vh-{start}-{end}-{orbit}-{track}.zarr'.lower()
    for polarization in ('vh','vv'):
        tag=stem.replace('-vh-',f'-{polarization}-')
        url=f'{HF}{tag}/burst_0/'
        try:
            header,p=read(url+'echo/zarr.json',5000)
            if not header:
                continue
            x=json.loads(header)
            if x['data_type']!='complex64':
                raise ValueError('Unexpected native baseline data type')
            try:
                _,signal=read(url+'echo/c/0/0',450_000)
            except (requests.RequestException,ValueError) as error:
                signal=dict(error_class=type(error).__name__, bytes=0)
            return dict(bucket_entry=tag, official_echo_array_shape=x['shape'],echo_metadata=p,
                        first_echo_object=signal,finite_signal_decoded=False,echo_bytes_saved=False)
        except (requests.RequestException,ValueError):
            continue
    return dict(transport_verified=False)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('output',type=Path)
    args=a.parse_args()
    scenes,groups,cmr,group_receipt=catalogue()
    index,index_receipt=read(ARCHIVE,20_000)
    source_js,js_receipt=read(SCRIPT,50_000)
    if not all(s in source_js for s in (b'Time UTC(hh24mmss)',b'Longitude',b'Latitude')):
        raise ValueError('Published field mapping was changed')
    platforms=sorted(set(m.decode() for m in re.findall(rb'href="([A-Z]{3})/"',index)))
    if len(platforms)!=11:
        raise ValueError('Official navigation platform roster changed')
    with ThreadPoolExecutor(8) as pool:
        pending={}
        for name in SPANISH:
            focus=groups if name.endswith('1F23') else {}
            pending[name]=[pool.submit(spanish,v,scenes[name],focus) for v in platforms]
        islands={name:pool.submit(cefas,scenes[name]) for name in ENGLISH}
        baselines={name:pool.submit(hf_baseline,name) for name in SPANISH+ENGLISH}
    output=dict(public_cmr_receipt=cmr,valencia_iw3_cmr_receipt=group_receipt,
                csic_index_receipt=index_receipt,field_definition_receipt=js_receipt, targets={},
                position_or_identity_data_saved=False, formal_scoring_performed=False)
    for name,scene in scenes.items():
        data=dict(raw_cmr_ids=scene['ids'],start_utc=scene['start'].isoformat(),end_utc=scene['end'].isoformat(),
                  native_baseline=baselines[name].result())
        if name in pending:
            rows=[]
            for future in pending[name]:
                try:
                    rows.append(future.result())
                except (requests.RequestException,ValueError) as error:
                    rows.append(dict(file_status='bounded_transport_unresolved',error_class=type(error).__name__))
            data['csic_nav']=rows
        else:
            try:
                data['cefas_ferrybox']=islands[name].result()
            except (requests.RequestException,ValueError) as error:
                data['cefas_ferrybox']=dict(file_status='bounded_transport_unresolved',error_class=type(error).__name__)
        output['targets'][name]=data
    args.output.write_text(json.dumps(output,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
