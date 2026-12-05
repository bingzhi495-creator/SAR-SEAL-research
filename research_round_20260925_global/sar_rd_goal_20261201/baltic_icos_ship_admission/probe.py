"""Compare public ICOS GPS coordinates with the measured Baltic 5996 acquisition."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import re

import numcodecs
import numpy as np
import requests
from pyproj import Transformer
from shapely.geometry import Point, Polygon
from shapely.ops import transform, unary_union


ICOS = 'https://zarr.icos-cp.eu'
CRUISE = '34FM20250601'
STATION = 'DE-SOOP-Finnmaid'
FIXED_STATION = 'SE-FOS-Östergarnsholm'
L2 = 'https://meta.icos-cp.eu/objects/mtoxHZe7J8aK_RwObHHvxHDV'
CMR = 'https://cmr.earthdata.nasa.gov/search/granules.json'
RAW = 'S1A_IW_RAW__0SDV_20250724T045956_20250724T050028_060221_077BCD_5996'
TIME_DAY = '2025-07-24'
ZARR = f'{ICOS}/icos-socat.zarr/{CRUISE}/'
PADDING = (0, 30, 180, 900)
PROJECT = Transformer.from_crs(4326, 3035, always_xy=True).transform
VARIABLE = 'icos-socat._obs.fCO2'


def read(url, maximum, *, query=None, accept=None):
    headers = {'Accept-Encoding':'identity'}
    if accept:
        headers['Accept'] = accept
    with requests.Session() as session:
        from urllib3.util import Retry
        retry=Retry(total=3, backoff_factor=0.4, status_forcelist=[502,503,504], allowed_methods={'GET'})
        session.mount('https://', requests.adapters.HTTPAdapter(max_retries=retry))
        response=session.get(url, params=query, headers=headers, stream=True, timeout=(8,20),
                             auth=lambda prepared: prepared)
        response.raise_for_status()
        body = response.raw.read(maximum+1, decode_content=True)
        if len(body)>maximum:
            raise ValueError('A public data-source response exceeded its bounded scope')
        proof = dict(url=requests.Request('GET',url,params=query).prepare().url,
                     response_http=response.status_code, bytes=len(body), sha256=sha256(body).hexdigest())
        if response.headers.get('X-Data-Doi'):
            proof['data_doi']=response.headers['X-Data-Doi']
        return body,proof


def js(url, maximum=150_000, query=None):
    raw,proof=read(url,maximum,query=query,accept='application/json')
    return json.loads(raw),proof


def clocks(s):
    seconds = re.sub(r'(\.\d{6})\d+', r'\1', s)
    date = datetime.fromisoformat(seconds.replace('Z', '+00:00'))
    return date.replace(tzinfo=timezone.utc) if date.tzinfo is None else date.astimezone(timezone.utc)


def stamp(ns):
    seconds = np.datetime64(ns,'ns').astype('int64') / 1e9
    return datetime.fromtimestamp(seconds,timezone.utc)


def geometry(row):
    return unary_union([Polygon(zip(c[1::2],c[::2])) for group in row['polygons'] for text in group
                        for c in [list(map(float,text.split()))]])


def radar(project):
    raw,raw_proof=js(CMR,query={'provider':'ASF','producer_granule_id':RAW,'page_size':10})
    matches=raw['feed']['entry']
    if not matches or not all(r['producer_granule_id']==RAW for r in matches):
        raise ValueError('Exact registered Sentinel RAW scene was not verified')
    first=matches[0]
    raw_footprint=geometry(first)
    if not raw_footprint.is_valid or not all(raw_footprint.equals(geometry(r)) for r in matches):
        raise ValueError('CMR RAW geometry failed duplicate control')
    start,end=clocks(first['time_start']),clocks(first['time_end'])
    bounds = ','.join(str(v) for v in raw_footprint.bounds)
    more,burst_proof=js(CMR,300_000,{'collection_concept_id':'C2709161906-ASF',
        'temporal':'2025-07-24T04:59:50Z,2025-07-24T05:00:36Z','bounding_box':bounds,'page_size':200})
    entries={row['title']:row for row in more['feed']['entry'] if any('_060221_077BCD_' in x['href'] for x in row['links'])}
    ref=json.loads((project/'baltic_july_regional_access'/'result.json').read_text(encoding='utf8'))['full_group_geometry']
    scopes={'mother':(start,end,raw_footprint)}
    found={}
    for key,expected in ref.items():
        row=entries[expected['title']]
        a,b=clocks(expected['radar_first_utc']),clocks(expected['radar_last_utc'])
        if abs((a-clocks(row['time_start'])).total_seconds()) > .002:
            raise ValueError('CMR burst clock and previously measured first pulse differ')
        scopes[key]=a,b,geometry(row)
        found[key]=dict(cmr_id=row['id'],nominal_title=row['title'],first_pulse_utc=a.isoformat(),last_reconstructed_pulse_utc=b.isoformat())
    return (dict(raw_cmr_ids=[r['id'] for r in matches],first_utc=start.isoformat(),last_utc=end.isoformat(),
                 raw_proof=raw_proof,burst_proof=burst_proof,measured_group_windows=found),scopes)


def zarr_array(key):
    meta,receipt=js(ZARR+key+'/.zarray',2500)
    if meta['shape']!=[50_157] or meta['chunks']!=meta['shape'] or meta['filters'] is not None:
        raise ValueError('Unexpected layout of the pinned public cruise array')
    compressed,proof=read(ZARR+key+'/0',600_000)
    raw=numcodecs.get_codec(meta['compressor']).decode(compressed)
    items=np.frombuffer(raw,dtype=meta['dtype'])
    if items.shape!=(50_157,):
        raise ValueError('Cruise array byte decode does not match its published shape')
    return items, dict(array_metadata=receipt, coordinate_chunk=proof, dtype=meta['dtype'])


def coordinate_data():
    info,proof=js(ZARR+'.zattrs',40_000)
    if info['object_pid'] != '11676/mtoxHZe7J8aK_RwObHHvxHDV' or info['station_id']!=STATION:
        raise ValueError('The Zarr cruise was not bound to the registered provider object')
    data={key:zarr_array(key) for key in ('time','lat','lon')}
    time,lat,lon=(data[key][0] for key in ('time','lat','lon'))
    if np.any(np.isnat(time)) or np.any(time[1:]<time[:-1]):
        raise ValueError('Time ordering or non-finite time failed on independent array read')
    select=(time>=np.datetime64(TIME_DAY)) & (time<np.datetime64('2025-07-25'))
    valid=np.isfinite(lat) & np.isfinite(lon) & (abs(lat)<=90) & (abs(lon)<=180)
    rows=[(stamp(t),Point(x,y)) for t,x,y in zip(time[select&valid],lon[select&valid],lat[select&valid])]
    return rows,dict(identity_proof=proof,source_object=L2,source_license=info['license_url'],
                     day_all_time_rows=int(np.count_nonzero(select)),day_valid_positions=len(rows),
                     decoded_time_bounds_utc=[stamp(time[0]).isoformat(),stamp(time[-1]).isoformat()],
                     day_time_bounds_utc=[rows[0][0].isoformat(),rows[-1][0].isoformat()] if rows else None,
                     arrays={key:entry[1] for key,entry in data.items()})


def time_gap(t,start,end):
    return max((start-t).total_seconds(),(t-end).total_seconds(),0.0)


def evaluate(rows,scopes):
    result={}
    for key,(a,b,shape) in scopes.items():
        nearest=min(rows,key=lambda v:time_gap(v[0],a,b),default=None)
        before=max((t for t,_ in rows if t<a),default=None)
        after=min((t for t,_ in rows if t>b),default=None)
        geographically=[(t,p) for t,p in rows if shape.covers(p)]
        spatial_nearest=min((time_gap(t,a,b) for t,_ in geographically),default=None)
        values={}
        metric=transform(PROJECT,shape)
        for pad in PADDING:
            near=[(t,p) for t,p in rows if time_gap(t,a,b)<=pad]
            f=min((metric.distance(transform(PROJECT,p)) for _,p in near),default=None)
            values[pad]=dict(observations=len(near),inside_polygon=sum(shape.covers(p) for _,p in near),
                             min_distance_km=round(f/1000,3) if f is not None else None)
        midpoint=a+(b-a)/2
        brackets={r: (any(0<(midpoint-t).total_seconds()<=r for t,_ in geographically)
                      and any(0<(t-midpoint).total_seconds()<=r for t,_ in geographically)) for r in (30,60,180)}
        result[key]=dict(windows=values,day_inside_nominal_polygon=len(geographically),
                         day_closest_time_inside_polygon_seconds=spatial_nearest,brackets_both_sides_at_group_midpoint=brackets,
                         last_sample_before_utc=before.isoformat() if before is not None else None,
                         first_sample_after_utc=after.isoformat() if after is not None else None,
                         day_closest_timing=nearest[0].isoformat() if nearest else None,
                         day_closest_timing_distance_seconds=time_gap(nearest[0],a,b) if nearest else None)
    return result


def filtered_csv(parameters, maximum=400_000):
    raw,proof=read(ICOS+'/query',maximum,query={'id':VARIABLE,'apply_qc':'false','format':'csv','max_rows':2000,**parameters})
    rows=list(csv.DictReader(io.StringIO(raw.decode('utf8'))))
    if len(rows)==2000:
        raise ValueError('REST control reached its row cap')
    return rows,proof


def deployment_label(index):
    root=ICOS+'/icos-socat.zarr/_obs/cruise/'
    meta,descriptor=js(root+'.zarray',5000)
    if meta['shape']!=meta['chunks'] or not (0<=index<meta['shape'][0]):
        raise ValueError('Invalid cruise index for the public archive')
    chunk,proof=read(root+'0',25000)
    values=numcodecs.get_codec(meta['compressor']).decode(chunk)
    for codec in reversed(meta['filters'] or []):
        values=numcodecs.get_codec(codec).decode(values)
    if len(values)!=meta['shape'][0]:
        raise ValueError('Public cruise-index lookup has an inconsistent shape')
    return str(values[index]),dict(metadata=descriptor,chunk=proof)


def crosscheck(reference,scopes):
    time_range={'start':TIME_DAY,'end':'2025-07-25'}
    near={'start':'2025-07-24T04:56:00Z','end':'2025-07-24T05:04:00Z'}
    area=dict(near,lat_min=53,lat_max=58,lon_min=13,lon_max=24)
    jobs={'cruise_day':dict(time_range,cruise=CRUISE), 'station_day':dict(time_range,station=STATION),
          'cruise_near':dict(near,cruise=CRUISE), 'regional_any_platform':area,
          'regional_fixed_station':dict(area,station=FIXED_STATION)}
    responses={key:filtered_csv(parameters) for key,parameters in jobs.items()}
    primary,pg=responses['cruise_day']
    original={t:p for t,p in reference}
    differences=[]
    for row in primary:
        t=clocks(row['time'])
        q=Point(float(row['longitude']),float(row['latitude']))
        if t in original:
            differences.append(original[t].distance(q))
    regional=[]
    p0=scopes['mother'][2]
    for row in responses['regional_any_platform'][0]:
        if row['deployment']!=row['cruise_idx']:
            raise ValueError('Reported deployment and cruise indices do not match')
        source,index_proof=deployment_label(int(row['cruise_idx']))
        x,p=js(f'{ICOS}/icos-socat.zarr/{source}/.zattrs',25_000)
        pxy=Point(float(row['longitude']),float(row['latitude']))
        regional.append(dict(time_utc=clocks(row['time']).isoformat(),fixed=x['fixed'],
                             fixed_station_metadata_matches=x['station_id']==FIXED_STATION,
                             source_level2=x['source_doi'],inside_mother=p0.covers(pxy),
                             distance_to_mother_km=round(transform(PROJECT,p0).distance(transform(PROJECT,pxy))/1000,3),
                             inside_measured_group_nominal_polygons={
                                 name: v[2].covers(pxy) for name,v in scopes.items() if name!='mother'},
                             reference_metadata=p,source_index=index_proof))
    return dict(sources={key:dict(receipt=rec,rows=len(records)) for key,(records,rec) in responses.items()},
                day_cruise_and_station_bytes_match=pg['sha256']==responses['station_day'][1]['sha256'],
                day_records_with_same_report_time=len(differences),max_abs_coordinate_change_deg=max(differences,default=None),
                regional_all_and_fixed_station_bytes_match=(responses['regional_any_platform'][1]['sha256']
                                                            ==responses['regional_fixed_station'][1]['sha256']),
                regional_rows_platform_scope=regional)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    geo,scopes=radar(args.project)
    points,measurement=coordinate_data()
    result=dict(radar=geo, cruise=measurement, direct_comparison=evaluate(points,scopes),
                full_area_detector_scored=False, archived_positions_or_vessel_ids_retained=False,
                wave_bytes_received=0, second_delivery_status='not_completed')
    args.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    result['same_archive_second_delivery_path']=crosscheck(points,scopes)
    result['second_delivery_status']='completed'
    args.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
