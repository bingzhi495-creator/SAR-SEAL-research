"""Resolve the river map and a complete independently published daily cargo/tanker member."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from struct import unpack_from
import sys
import zlib

import pyarrow.parquet as pq
import requests

import verify_scene
from verify_scene import HERE, PUBLIC, aggregate, municipal_water
from boston_pair import session

sys.path.insert(0,str(PUBLIC/'sf_federal_water_mask'))
from sf_nhd_water import common_outline

ARCHIVE='https://zenodo.org/records/22169952/files/national_port_ais_2025.zip'
ARCHIVE_ALT='https://zenodo.org/api/records/23943768/files/national_port_ais_2025.zip/content'
ARCHIVE_SIZE=490_136_859
HEADER=423_296_270
COMPRESSED=1_345_101
RAW_LENGTH=1_707_266
EXPECTED_CRC=0x5366942b
MEMBER='year=2025/month=02/pings_2025-02-09.parquet'


def get_part(start,length):
    end=start+length-1
    headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'}
    for url in (ARCHIVE,ARCHIVE_ALT):
        try:
            with session() as client:
                with client.get(url,params={'download':1},headers=headers,timeout=(6,15),stream=True,
                                allow_redirects=False) as response:
                    if (response.status_code,response.headers.get('Content-Range'))!=(206,f'bytes {start}-{end}/{ARCHIVE_SIZE}'):
                        raise ValueError(f'Unexpected archive response {response.status_code}')
                    body=response.raw.read(length+1)
                if len(body)!=length:
                    raise ValueError('Incomplete exact archive response')
                return body
        except (requests.RequestException,OSError,ValueError) as failure:
            last=failure
    raise last


def member_data(aperture, clock):
    header=get_part(HEADER,30)
    if header[:4]!=b'PK\x03\x04' or unpack_from('<H',header,8)[0]!=8:
        raise ValueError('Invalid expected ZIP member header')
    name_len, extra_len=unpack_from('<HH',header,26)
    if not 0<name_len<=300:
        raise ValueError('Unexpected member filename width')
    name=get_part(HEADER+30,name_len).decode('utf8')
    if name!=MEMBER:
        raise ValueError('Unexpected member identity')
    start=HEADER+30+name_len+extra_len
    packed=get_part(start,COMPRESSED)
    data=zlib.decompress(packed,-15)
    if len(data)!=RAW_LENGTH or zlib.crc32(data)!=EXPECTED_CRC:
        raise ValueError('Archive member failed verified CRC or length')
    cols=['mmsi','timestamp','lon','lat','vessel_type','sog','source_file']
    table=pq.ParquetFile(BytesIO(data)).read(columns=cols)
    center=clock[0]+(clock[1]-clock[0])/2
    lo,hi=center-timedelta(seconds=180),center+timedelta(seconds=180)
    bounds=aperture.buffer(.018).bounds
    tracks=defaultdict(set)
    local_rows=window_rows=0
    for row in table.to_pylist():
        if row['source_file']!='ais-2025-02-09.csv.zst':
            raise ValueError('Archive member switched official source file')
        t=row['timestamp']
        if t is None:
            continue
        t=t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)
        if not lo<=t<=hi:
            continue
        window_rows+=1
        x,y=row['lon'],row['lat']
        if x is None or y is None or not (bounds[0]<=x<=bounds[2] and bounds[1]<=y<=bounds[3]):
            continue
        local_rows+=1
        tracks[row['mmsi']].add((t.timestamp(),x,y,row['vessel_type'] if row['vessel_type'] is not None else -1,
                               row['sog'] if row['sog'] is not None else -1.))
    return tracks,dict(archive=ARCHIVE,member=MEMBER,verified_crc32=f'{EXPECTED_CRC:08x}',
                       verified_exact_archive_interval=[start,start+COMPRESSED-1],member_rows=table.num_rows,
                       exact_window_rows=window_rows,expanded_scene_rows=local_rows,
                       exact_received_bytes=COMPRESSED+30+name_len,sha256=sha256(packed).hexdigest())


def run(map_only=False):
    old=json.loads((HERE/'result.json').read_bytes())
    record=old['radar']
    aperture=common_outline(record)
    times=record['tx_ref_times_utc']
    clock=(datetime.fromisoformat(times[0]),datetime.fromisoformat(times[-1]))
    if map_only:
        previous = json.loads((HERE/'map_and_complete_cargo_tanker.json').read_bytes())
        day,counts = previous['cargo_tanker_archive'],previous['aggregate_references']
        if day.get('verified_crc32')!=f'{EXPECTED_CRC:08x}' or any(row['all'] for row in counts.values()):
            raise ValueError('A map-only replay requires a validated member with all nominal match counts zero')
        _,geom=municipal_water(aperture)
        counts={role:{**row,'civil_water':0,'civil_water_speed_ge_1kn':0} for role,row in counts.items()}
    else:
        with ThreadPoolExecutor(2) as pool:
            map_future=pool.submit(municipal_water,aperture)
            day_future=pool.submit(member_data,aperture,clock)
            try:
                water,geom=map_future.result()
            except (requests.RequestException,OSError,ValueError) as failure:
                water,geom=None,dict(source=verify_scene.WATER,failure=type(failure).__name__,message=str(failure)[:100])
            try:
                tracks,day=day_future.result()
                counts=aggregate(tracks,aperture,water,clock)
            except (requests.RequestException,OSError,ValueError) as failure:
                day,counts=dict(failure=type(failure).__name__,message=str(failure)[:100]),None
    report=dict(city_river_map=geom,cargo_tanker_archive=day,aggregate_references=counts,
                original_AIS_records_written=0,CPHD_science_bytes_read=0,formal_scoring=False)
    (HERE/'map_and_complete_cargo_tanker.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--map-only',action='store_true',help='Reuse the existing complete CRC verified zero-match cargo/tanker receipt')
    run(parser.parse_args().map_only)
