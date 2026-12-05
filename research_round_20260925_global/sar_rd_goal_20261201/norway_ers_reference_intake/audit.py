"""Bounded anonymous ERS catch-operation audit for one published Norwegian RFInject pass."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import struct
import zipfile
import zlib

import requests
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

RAW = 'S1A_IW_RAW__0SDV_20240311T154317_20240311T154350_052936_06685C_6669'
CMR = 'https://cmr.earthdata.nasa.gov/search/granules.json'
ERS = 'https://register.fiskeridir.no/vms-ers/ERS/elektronisk-rapportering-ers-2024.zip'
ICE = 'https://ocean.ices.dk/api/Download/'
NOAA = 'https://www.ncei.noaa.gov/access/services/data/v1'
SIZE = 24_797_704
GROUP_ID = {30: 'G2893285837-ASF', 33: 'G2893286673-ASF'}
DAY = '2024-03-11'
PREFIX_BYTES = 5_000_000
END_REPORT_DAY = datetime(2024, 4, 1, tzinfo=timezone.utc)


def read(url, cap, *, params=None, body=None, headers=None, direct=False):
    with requests.Session() as session:
        session.trust_env = not direct
        session.auth = lambda prepared: prepared
        verb = 'GET' if body is None else 'POST'
        header = {'Accept-Encoding': 'identity', **(headers or {})}
        with session.request(verb,url,params=params,json=body,headers=header,stream=True,timeout=(9,25)) as r:
            r.raise_for_status()
            if headers and r.status_code != 206:
                raise ValueError('Expected an anonymous HTTP byte range')
            value = r.raw.read(cap + 1, decode_content=True)
            if len(value) > cap:
                raise ValueError('Public response exceeded a bounded request')
            return value, dict(url=r.url, status=r.status_code, bytes=len(value),
                               sha256=sha256(value).hexdigest(), content_range=r.headers.get('Content-Range'))


def json_read(url, cap=500_000, **kwargs):
    raw, proof = read(url, cap, **kwargs)
    return json.loads(raw), proof


def utc(s):
    return datetime.fromisoformat(s.replace('Z','+00:00'))


def report_clock(s):
    return datetime.strptime(s, '%d.%m.%Y %H:%M:%S').replace(tzinfo=timezone.utc)


def geometry(row):
    return unary_union([Polygon(list(zip(coords[1::2],coords[::2])))
                        for group in row['polygons'] for text in group
                        for coords in [list(map(float,text.split()))]])


def radar(project):
    seed, raw_proof = json_read(CMR, params={'provider':'ASF','producer_granule_id':RAW})
    rows = seed['feed']['entry']
    if len(rows) != 2 or not all(v['producer_granule_id'] == RAW for v in rows):
        raise ValueError('Unexpected exact CMR RAW product match')
    footprint = geometry(rows[0])
    if not footprint.equals(geometry(rows[1])) or not footprint.is_valid:
        raise ValueError('CMR RAW footprint control failed')
    seed, band_proof = json_read(CMR, params={
        'collection_concept_id':'C2709161906-ASF', 'concept_id[]':list(GROUP_ID.values()), 'page_size':10})
    burst = {row['id']:row for row in seed['feed']['entry']}
    if set(burst) != set(GROUP_ID.values()):
        raise ValueError('CMR matched IW1 footprint pair unavailable')
    windows = {'mother': (utc(rows[0]['time_start']), utc(rows[0]['time_end']), footprint)}
    result = dict(name=RAW, mother_ids=[x['id'] for x in rows], raw_proof=raw_proof, iw1_proof=band_proof,
                  earlier_measured_joint_search_km2=641.6043,
                  group_windows={})
    for group, cid in GROUP_ID.items():
        row = burst[cid]
        if '_IW1_' not in row['title'] or not any('_052936_06685C_' in link['href'] for link in row['links']):
            raise ValueError('Wrong IW1 acquisition binding')
        start = utc(row['time_start'])
        measured = json.loads((project/'norway_rd_search'/f'signal_{group}.json').read_text(encoding='utf8'))
        first, last = (utc(measured[key]) for key in ('first_utc','last_utc'))
        if abs((first-start).total_seconds()) > .002 or last > utc(row['time_end']):
            raise ValueError('CMR time and published measured pulse receipt disagree')
        windows[str(group)] = first,last,geometry(row).intersection(footprint)
        result['group_windows'][str(group)] = dict(cmr_id=cid, first_pulse_utc=first.isoformat(),
                                                  last_pulse_utc=last.isoformat())
    return result,windows


def archive_index():
    data, receipt = read(ERS,65_536,headers={'Range':'bytes=-65536'},direct=True)
    bounds = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', receipt['content_range'])
    if not bounds or tuple(map(int,bounds.groups())) != (SIZE-65_536,SIZE-1,SIZE):
        raise ValueError('Wrong exact ERS 2024 release archive extent')
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        members = z.infolist()
    dca, = [m for m in members if m.filename.endswith('-fangstmelding-dca.csv')]
    start = dca.header_offset + SIZE - 65_536
    return dca,start,dict(receipt,archive_bytes=SIZE,member_names=[m.filename for m in members],
                          dca_compressed_bytes=dca.compress_size,dca_uncompressed_bytes=dca.file_size,
                          dca_member_crc32=f'{dca.CRC:08x}')


def source_lines(stream, budget, receipt):
    codec = zlib.decompressobj(-15)
    h = sha256()
    prefix = stream.read(30)
    header = struct.unpack('<4s5H3I2H', prefix)
    if header[0] != b'PK\x03\x04' or header[3] != 8 or header[2] & 1:
        raise ValueError('Unexpected ERS member compression or header')
    extras = stream.read(sum(header[-2:]))
    if not extras[:header[-2]].decode('utf8').endswith('-fangstmelding-dca.csv'):
        raise ValueError('ZIP local and official DCA member names disagree')
    h.update(prefix+extras)
    receipt['read_bytes'] = len(prefix) + len(extras)
    carry = b''
    while receipt['read_bytes'] < budget:
        chunk = stream.read(min(65_536,budget-receipt['read_bytes']))
        if not chunk:
            break
        h.update(chunk)
        receipt['read_bytes'] += len(chunk)
        receipt['sha256_read'] = h.hexdigest()
        *lines,carry = (carry+codec.decompress(chunk)).split(b'\n')
        for line in lines:
            yield line.decode('utf-8-sig') + '\n'


def tow(row):
    first = report_clock(row['Starttidspunkt'])
    last = report_clock(row['Stopptidspunkt'])
    def point(prefix):
        return Point(*(float(row[f'{prefix}posisjon {direction}'].replace(',','.'))
                       for direction in ('lengde','bredde')))
    a,b = point('Start'),point('Stop')
    if first > last or any(not -180 <= v.x <= 180 or not -90 <= v.y <= 90 for v in (a,b)):
        raise ValueError('Invalid recorded operation interval')
    vessel = row['Fartøy ID'].strip() or row['Radiokallesignal (ERS)'].strip()
    if not vessel:
        raise ValueError('Missing fleet identity for deduplication')
    key = vessel, first, last, a.x, a.y, b.x, b.y, row['Redskap - hovedgruppe (kode)']
    return key, (a,b)


def distance(t, start, end):
    return max((start-t).total_seconds(),(t-end).total_seconds(),0)


def screen_windows(windows, operations):
    by_window = {}
    for name,(start,end,region) in windows.items():
        inside = []
        pair_eval = Counter()
        species = set()
        for key,(points,caught) in operations.items():
            vessel,first,last,*_ = key
            a,b = points
            endpoint = [(t,region.covers(p)) for t,p in ((first,a),(last,b))]
            valid_distances = [distance(t,start,end) for t,yes in endpoint if yes]
            if valid_distances:
                near = min(valid_distances)
                inside.append((near,vessel))
                if near <= 900:
                    species.update(caught)
            if first <= end and last >= start:
                pair_eval['simultaneous_intervals_with_any_endpoint_in_polygon'] += any(yes for _,yes in endpoint)
                pair_eval['simultaneous_intervals_with_both_endpoints_in_polygon'] += all(yes for _,yes in endpoint)
                pair_eval['simultaneous_intervals_with_straight_chord_crossing_screen'] += (
                    region.intersects(LineString([(a.x,a.y),(b.x,b.y)])) if not a.equals(b) else region.covers(a))
        cut = {n:dict(operations=sum(d<=n for d,_ in inside),unique_vessels=len({v for d,v in inside if d<=n}))
               for n in (0,30,180,900)}
        by_window[name]=dict(by_endpoints_seconds=cut, closest_endpoint_seconds=min((d for d,_ in inside),default=None),
                             operations_with_any_endpoint_in_nominal_polygon=len(inside),
                             possible_operations_by_span=dict(pair_eval), distinct_catch_species_codes_within_900s=len(species))
    return by_window


def ers(windows):
    member, start, index = archive_index()
    proof = dict(range_start=start, range_end=start+PREFIX_BYTES-1, cap_bytes=PREFIX_BYTES)
    expected=f'bytes {proof["range_start"]}-{proof["range_end"]}/{SIZE}'
    operations = {}
    all_rows = Counter()
    valid_seconds = Counter()
    first_report = None
    previous = None
    day_start=utc(DAY+'T00:00:00Z')
    day_end=utc('2024-03-12T00:00:00Z')
    with requests.Session() as session:
        session.trust_env=False
        params={'Range':f'bytes={start}-{start+PREFIX_BYTES-1}', 'Accept-Encoding':'identity'}
        with session.get(ERS,headers=params,stream=True,timeout=(9,30)) as r:
            if r.status_code != 206 or r.headers.get('Content-Range') != expected:
                raise ValueError('Wrong bounded ERS DCA response scope')
            proof.update(http=206, content_range=expected)
            stream = csv.DictReader(source_lines(r.raw,PREFIX_BYTES,proof),delimiter=';')
            for row in stream:
                all_rows['decoded_data_rows'] += 1
                message = report_clock(row['Meldingstidspunkt'])
                first_report = first_report or message
                if previous and message < previous:
                    all_rows['recorded_report_time_backward_steps'] += 1
                previous = message
                if message >= END_REPORT_DAY and all_rows['recorded_report_time_backward_steps']==0:
                    break
                if not all(row.get(key) for key in ('Starttidspunkt','Stopptidspunkt')):
                    continue
                try:
                    key,points = tow(row)
                except (ValueError,TypeError,AttributeError):
                    all_rows['invalid_activity_rows'] += 1
                    continue
                _,first,last,*_ = key
                if first>=day_end or last<day_start:
                    continue
                all_rows['target_day_valid_rows'] += 1
                valid_seconds.update((first.second,last.second))
                if key not in operations:
                    operations[key]=points,set()
                if row['Art FAO (kode)'].strip():
                    operations[key][1].add(row['Art FAO (kode)'].strip())
    result=dict(source_receipt=index, prefix_receipt=proof, first_report_utc=first_report.isoformat(),
                last_report_utc=previous.isoformat(), report_cut_reached=previous>=END_REPORT_DAY,
                all_rows=all_rows, exact_time_seconds_histogram=valid_seconds,
                day_distinct_activity_intervals=len(operations), day_distinct_fishing_vessel_keys=len({k[0] for k in operations}),
                candidates=screen_windows(windows,operations), complete_annual_dca=False)
    return result


def other(windows):
    first,last,region=windows['mother']
    w,s,e,n=region.bounds
    rect=dict(longitudeWest=w,longitudeEast=e,latitudeSouth=s,latitudeNorth=n)
    codes,inventory=json_read(ICE+'GetDatasets',5000)
    def ice(code):
        periods={'day':(DAY+'T00:00:00Z','2024-03-12T00:00:00Z'),
                 'near':(DAY+'T15:40:17Z',DAY+'T15:46:50Z')}
        out={}
        for k,(a,b) in periods.items():
            x,r=json_read(ICE+'GetStationList',70_000,params={'pageSize':20},
                          body=dict(rect,dataset=code,dateFrom=a,dateTo=b))
            out[k]=dict(receipt=r,source_rows=x['count'],pages=x['totalPages'])
        return code,out
    params=dict(dataset='global-marine', startDate=DAY, endDate=DAY,
                boundingBox=f'{n+.01},{w-.01},{s-.01},{e+.01}',format='json',includeStationLocation='true')
    with ThreadPoolExecutor(5) as pool:
        noaa = pool.submit(json_read,NOAA,150_000,params=params)
        ice_results=dict(pool.map(ice,[i['code'] for i in codes]))
    rows,report=noaa.result()
    return dict(noaa=dict(report, regional_reports=len(rows)),ices_index_receipt=inventory,ices=ice_results)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    sat,windows=radar(args.project)
    with ThreadPoolExecutor(2) as workers:
        catch=workers.submit(ers,windows)
        sources=workers.submit(other,windows)
    result=dict(radar=sat,open_ers=catch.result(),other_observation_catalogues=sources.result(),
                identities_coordinates_raw_or_scores_saved=False,formal_detector_score=None)
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
