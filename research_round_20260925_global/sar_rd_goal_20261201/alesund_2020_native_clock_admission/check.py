"""Bounded audit of a public NTNU archive and ordinary open Sentinel-1 products."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import runpy
import struct
from urllib.parse import urlparse
import zlib

import numpy as np
import pyarrow.parquet as pq
import requests
import shapely
from shapely.geometry import box, shape
from urllib3.exceptions import HTTPError as StreamError

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
RECORD = "https://zenodo.org/api/records/8064564"
ARCHIVE = RECORD+"/files/parquets.zip/content"
RAW = "https://api.daac.asf.alaska.edu/services/search/param"
NEAR = (3.0,61.0,9.0,65.0)
TOTAL_SIZE = 259267623


def get(url, cap, expect, params=None, interval=None):
    headers={"Accept-Encoding":"identity"}
    if interval is not None:
        left,right=interval
        headers["Range"]=f"bytes={left}-{right}"
    for i in range(3):
        try:
            with requests.get(url,params=params,stream=True,auth=lambda d:d,timeout=(6,10),headers=headers) as response:
                status=response.status_code
                range_value=response.headers.get('Content-Range')
                seen=dict(url=url,query=params,http=status,requested_range=interval,content_range=range_value,attempts=i+1)
                if status!=expect:
                    continue
                if interval is not None and range_value!=f"bytes {left}-{right}/{TOTAL_SIZE}":
                    raise ValueError("Official server ignored or shifted selected byte range")
                b=response.raw.read(cap+1,decode_content=True)
        except (requests.RequestException, StreamError, OSError) as e:
            seen=dict(url=url,query=params,requested_range=interval,network_failure=type(e).__name__,attempts=i+1)
            continue
        if len(b)>cap or (interval is not None and len(b)!=right-left+1):
            raise ValueError("Archive response did not meet size limits")
        return b,dict(seen,bytes=len(b),sha256=sha256(b).hexdigest())
    return None,seen


def index(tail):
    pos=tail.rfind(b'PK\x05\x06')
    _,disk,other,nlocal,ntotal,length,central_at,comment=struct.unpack_from('<4s4H2IH',tail,pos)
    at=central_at-(TOTAL_SIZE-len(tail))
    if (disk,other,comment)!=(0,0,0) or nlocal!=ntotal or at+length!=pos:
        raise ValueError("Invalid finite archive central directory")
    rows=[]
    for _ in range(ntotal):
        f=struct.unpack_from('<4s6H3I5H2I',tail,at)
        sig, method, crc, size, uncomp = (f[i] for i in (0,4,7,8,9))
        ln,extra,comm=f[10:13]
        if sig!=b'PK\x01\x02' or method!=8:
            raise ValueError("Unexpected public ZIP member record")
        name=tail[at+46:at+46+ln].decode('ascii')
        rows.append(dict(name=name,crc32=crc,offset=f[-1], compressed=size,raw_bytes=uncomp))
        at+=46+ln+extra+comm
    return rows


def member(rows):
    entry=min(rows,key=lambda item:item['compressed'])
    offsets=sorted(x['offset'] for x in rows)
    first=entry['offset']
    after=offsets[offsets.index(first)+1]
    span=after-first
    if span>6_000_000:
        raise ValueError("Smallest selected ordinary AIS member is over request budget")
    parts=[(a,min(a+699999,after-1)) for a in range(first,after,700000)]
    with ThreadPoolExecutor(max_workers=4) as p:
        read=list(p.map(lambda r:get(ARCHIVE,r[1]-r[0]+1,206,interval=r),parts))
    receipts=[rc for _,rc in read]
    if any(value is None for value,_ in read):
        return dict(member=entry,successful_parts=sum(value is not None for value,_ in read),parts=receipts),None
    blob=b''.join(value for value,_ in read)
    fields=struct.unpack_from('<4s5H3I2H',blob)
    cursor=30+fields[-1]+fields[-2]
    if fields[0]!=b'PK\x03\x04' or fields[3]!=8 or len(blob[cursor:])!=entry['compressed']:
        raise ValueError("Expected entire ZIP member without data descriptor or intervening records")
    raw=zlib.decompress(blob[cursor:],-15)
    if len(raw)!=entry['raw_bytes'] or zlib.crc32(raw)!=entry['crc32']:
        raise ValueError("ZIP member failed official stored CRC32")
    parquet=pq.ParquetFile(BytesIO(raw))
    schema=parquet.schema.names
    print('public coordinate schema',schema,flush=True)
    coord_fields=[next(k for k in schema if re.search(pattern,k,re.I)) for pattern in ('latitude|^lat$|^lat_deg$','longitude|^lon$|^lng$|^lon_deg$','datetime|timestamp|^time$|^date$|time_utc')]
    lat,lon,clock=(column.to_numpy() for column in parquet.read(columns=coord_fields).columns)
    valid=np.isfinite(lat)&np.isfinite(lon)&(np.abs(lat)<=90)&(np.abs(lon)<=180)
    if np.issubdtype(clock.dtype,np.datetime64):
        stamps=clock.astype('datetime64[ns]')
    else:
        stamps=np.asarray(clock,dtype='datetime64[ns]')
    valid &= ~np.isnat(stamps)
    days=stamps[valid].astype('datetime64[D]')
    return dict(member=entry,parts=receipts,crc_verified=True,columns=coord_fields,member_rows=len(lat),valid_time_position=int(valid.sum()),
                earliest=str(stamps[valid].min()),latest=str(stamps[valid].max()),date_span=np.unique(days).astype(str).tolist(),
                bounds=[float(np.floor(lon[valid].min())),float(np.floor(lat[valid].min())),
                        float(np.ceil(lon[valid].max())),float(np.ceil(lat[valid].max()))]),(lat[valid],lon[valid],stamps[valid])


def catalog(cache, bounds=NEAR):
    prior=runpy.run_path(str(PUBLIC/'sarfish_holdout_honduras_reference/probe.py'))
    registry=prior['registry'](cache)
    touches=[name for name,geo in registry.items() if geo.intersects(box(*bounds)) and '2020' in name.split('_')[5]]
    return dict(catalogue_products=len(registry), nominal_region_2020_count=len(touches), public_products=touches)


def asf(bbox, day):
    x0,y0,x1,y1=bbox
    params=dict(platform='Sentinel-1',beamMode='IW',processingLevel='RAW',start=str(day)+'T00:00:00Z',
                end=str(day)+'T23:59:59Z',bbox=f'{x0},{y0},{x1},{y1}',output='geojson',maxResults=100)
    b,r=get(RAW,300000,200,params=params)
    if b is None:
        return dict(receipt=r,unavailable=True),[]
    f=json.loads(b)['features']
    features=[]
    for row in f:
        geometry=shape(row['geometry']); p=row['properties']; features.append((p,geometry))
    return dict(receipt=r, catalogue_count=len(f), products=[item[0].get('fileID') for item in features]),features



def proof(raw_url):
    if urlparse(raw_url).scheme!="https" or urlparse(raw_url).hostname not in {
        "datapool.asf.alaska.edu", "sentinel1.asf.alaska.edu", "s1asfcontainers.s3.amazonaws.com", "s1asfcontainers.s3.us-west-2.amazonaws.com"
    }:
        raise ValueError("Expected official public archive routing URL")
    try:
        with requests.get(raw_url,headers={"Range":"bytes=0-31","Accept-Encoding":"identity"},stream=True,
                          auth=lambda z:z,timeout=(6,9),allow_redirects=True) as r:
            body=r.raw.read(32,decode_content=True)
            archive=(r.status_code==206 and body.startswith(b"PK\x03\x04"))
            return dict(publisher_url=raw_url, hops=[x.status_code for x in r.history]+[r.status_code],
                        redirect_hosts=[urlparse(x.url).hostname for x in r.history]+[urlparse(r.url).hostname],
                        body_prefix_bytes=len(body), usable_science_container=archive)
    except (requests.RequestException, StreamError, OSError) as e:
        return dict(publisher_url=raw_url,network_failure=type(e).__name__,usable_science_container=False)


def intersect(obs,features):
    lat, lon, current = obs
    output=[]
    for prop,geometry in features:
        input_start=np.datetime64(prop['startTime'].removesuffix('Z'),'ns')
        input_stop=np.datetime64(prop['stopTime'].removesuffix('Z'),'ns')
        if input_stop<=input_start or not geometry.is_valid:
            raise ValueError("Expected an official valid observation duration and footprint")
        covered=shapely.covers(geometry,shapely.points(lon,lat))
        off=np.maximum(np.maximum((input_start-current)/np.timedelta64(1,'s'),(current-input_stop)/np.timedelta64(1,'s')),0)
        result=dict(product=prop['fileID'],name=prop.get('sceneName'),start=prop['startTime'],end=prop['stopTime'],
                    absolute_AIS_clock_calibrated=False,raw_public_url=prop['url'],
                    in_footprint_entire_day=int(covered.sum()),
                    candidate_unsynced_received_rows={k:int(((off<=k)&covered).sum()) for k in (0,30,180)},
                    closest_unsynced_footprint_offset_s=float(np.min(off[covered])) if covered.any() else None)
        output.append(result)
    eligible=[item for item in output if item['candidate_unsynced_received_rows'][180]>0]
    with ThreadPoolExecutor(max_workers=3) as p:
        placements=p.map(proof,(item['raw_public_url'] for item in eligible))
        for item,state in zip(eligible,placements,strict=True):
            item['native_access']=state
    return output


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('cache',type=Path)
    ap.add_argument('output',type=Path)
    options=ap.parse_args()
    raw,r=get(RECORD,30_000,200)
    record=json.loads(raw)
    (file,)=record['files']
    if file['size']!=TOTAL_SIZE or file['key']!='parquets.zip':
        raise ValueError("Public object differs from the specified version")
    tail,t=get(ARCHIVE,4096,206,interval=(TOTAL_SIZE-4096,TOTAL_SIZE-1))
    rows=index(tail)
    summary,obs=member(rows)
    out=dict(record=r,central_directory=t,member_count=len(rows),
             compressed_member_size_min_max=[min(x['compressed'] for x in rows),max(x['compressed'] for x in rows)],
             member_probe=summary,public_registry=catalog(options.cache),scores_RD=None)
    print('member results', {k:v for k,v in summary.items() if k!='parts'},flush=True)
    if obs is not None:
        first=summary['date_span'][0]
        out['nasa_geo_catalogue_day_control'],products=asf(NEAR,first)
        out['record_to_raw_candidates']=intersect(obs,products)
    options.output.write_text(json.dumps(out,indent=2)+"\n",encoding='utf-8')
    print('catalogue',out['public_registry'],out.get('nasa_geo_catalogue_day_control'))
    print('matches',[(x['product'],x['candidate_unsynced_received_rows'],x.get('native_access')) for x in out.get('record_to_raw_candidates',[])])


if __name__=='__main__':
    main()

