from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from html import unescape
from io import BytesIO
import json
from math import cos, radians
from pathlib import Path
import re
import runpy
import struct

from pypdf import PdfReader
import requests
from requests.adapters import HTTPAdapter
from shapely.geometry import Point, Polygon, box
from shapely.ops import transform
from shapely import make_valid


STEM = '202401162155_SouthWest_RIC'
DMI = 'https://download.dmi.dk/public/ICESERVICE/'
VECTOR = f'{DMI}SIGRID3/2024/{STEM}/{STEM}.'
PDF = f'{DMI}ICECHARTS/2024/SouthWest/{STEM}_Colour_200.pdf'
TIDE = 'https://www.dmi.dk/fileadmin/user_upload/Bruger_upload/Tidevand/2024/Kapisillit.pdf'
GFJK = 'https://gfjk.gl/en/fisheries-control/'
PX = 'https://bank.stat.gl/api/v1/en/Greenland/FI/FI10/FIXFISH.px'
OCEAN = 'https://opendataapi.dmi.dk/v2/oceanObs/collections/'
SHP_LENGTH = 3_355_624
COMMON = Path(__file__).resolve().parents[1] / 'greenland_f263_kapisillit_native_support/probe.py'
ASF = 'https://cmr.earthdata.nasa.gov/search/granules.json?concept_id=G2837299425-ASF'
TIME_BEGIN = '2024-01-16T20:46:37.581062+00:00'
TIME_END = '2024-01-16T20:46:37.617744+00:00'
CHART_TIME = '2024-01-16T21:55:00+00:00'
PUBLIC_CODES = ('CT', 'CA', 'SA', 'FA', 'CB', 'SB', 'FB', 'POLY_TYPE', 'HATCH', 'OBS_METHOD', 'AREA_ID')


def read(url, cap, span=None):
    headers = {'Accept-Encoding': 'identity'}
    if span:
        headers['Range'] = f'bytes={span[0]}-{span[1]}'
        url += f'?ice_range={span[0]}-{span[1]}'
    with requests.Session() as session:
        session.auth = lambda req: req
        session.mount('https://', HTTPAdapter(max_retries=2))
        with session.get(url, stream=True, headers=headers, timeout=(5, 11)) as r:
            r.raise_for_status()
            status = r.status_code
            actual_range = r.headers.get('Content-Range')
            if span and (status != 206 or actual_range != f'bytes {span[0]}-{span[1]}/{SHP_LENGTH}'):
                raise ValueError('Unverified range in public SIGRID object')
            body = r.raw.read(cap + 1, decode_content=True)
    assert len(body) <= cap and (not span or len(body) == span[1] - span[0] + 1)
    return body, {'url': url, 'http_status': status, 'bytes': len(body), 'content_range': actual_range,
                  'sha256': sha256(body).hexdigest()}


def attributes(dbf):
    count, header, width = struct.unpack_from('<IHH', dbf, 4)
    names = [(dbf[i:i+11].split(b'\0')[0].decode(), dbf[i+16]) for i in range(32, header-1, 32)]
    assert dbf[header-1] == 13 and width == 1 + sum(length for _, length in names)
    rows = []
    for i in range(count):
        pos = header + i*width
        assert dbf[pos:pos+1] == b' '
        pos += 1
        record = {}
        for name, length in names:
            record[name] = dbf[pos:pos+length].decode('ascii').strip()
            pos += length
        if record['POLY_TYPE'] not in ('W', 'I'):
            raise ValueError('New polygon type requires review')
        rows.append({key: record[key] for key in PUBLIC_CODES})
    return rows


def parts_and_geometry(body):
    shape_type, _, _, _, _, nparts, npoints = struct.unpack_from('<i4dii', body, 8)
    assert shape_type == 5 and len(body) == 52 + nparts*4 + npoints*16
    sizes = struct.unpack_from(f'<{nparts}i', body, 52) + (npoints,)
    xy = list(struct.iter_unpack('<dd', body[52+nparts*4:]))
    assert len(xy) == npoints and sizes[0] == 0
    geometry = Polygon()
    for lo, hi in zip(sizes, sizes[1:]):
        ring = make_valid(Polygon(xy[lo:hi]))
        polygonal = [ring] if ring.geom_type in ('Polygon', 'MultiPolygon') else [g for g in ring.geoms if g.geom_type in ('Polygon', 'MultiPolygon')]
        for valid_polygon in polygonal:
            geometry = geometry.symmetric_difference(valid_polygon)
    return geometry


def station_collection(collection, *, controls=False):
    box_value = '-52.2,63.8,-50.05,64.65' if controls else '-50.65,64.3,-50.05,64.65'
    query = f'?bbox={box_value}&limit=30'
    if collection == 'observation':
        query += '&datetime=2024-01-16T20:41:00Z%2F2024-01-16T20:52:00Z'
    body, proof = read(f'{OCEAN}{collection}/items{query}', 48_000)
    data = json.loads(body)
    assert data['type'] == 'FeatureCollection' and data['numberReturned'] == len(data['features'])
    data.pop('timeStamp', None)
    proof['scientific_fields_sha256'] = sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return {'receipt': proof, 'number_returned': data['numberReturned'],
            'has_next': any(link['rel'] == 'next' for link in data['links'])}


def precise_receipt(idx, bounds, data):
    offset, length = (2*n for n in idx)
    content, head = read(VECTOR+'shp', 52, (offset, offset+51))
    assert struct.unpack_from('>I', content, 4)[0]*2 == length
    shape, *extent = struct.unpack_from('<i4d', content, 8)
    assert shape == 5
    bound = box(*extent)
    if not bound.intersects(bounds):
        return {'head': head, 'selection': 'outside bound'}, None
    if length > 60_000:
        return {'head': head, 'selection': 'nonlocal large water polygon left unread', 'polygon_type': data['POLY_TYPE']}, None
    content, record = read(VECTOR+'shp', length+8, (offset, offset+length+7))
    geom = parts_and_geometry(content)
    return {'head': head, 'record': record, 'selection': 'exact polygon', 'attributes': data}, geom


def local_metres(x, y, z=None):
    return ((x + 50.27) * 111_195 * cos(radians(64.435)), (y - 64.435) * 111_195)


def hours():
    radar = (datetime.fromisoformat(TIME_BEGIN), datetime.fromisoformat(TIME_END))
    chart = datetime.fromisoformat(CHART_TIME)
    return [round((chart - t).total_seconds(), 6) for t in radar]


def run():
    auxiliary = {'index': (VECTOR+'shx', 8192), 'attributes': (VECTOR+'dbf', 8192),
                 'projection': (VECTOR+'prj', 1024), 'chart': (PDF, 650_000), 'tide_table': (TIDE, 64_000),
                 'surveillance_public_description': (GFJK+'vessel-surveillance/', 250_000),
                 'inspection_statistics': (GFJK+'inspection-statistics/', 310_000),
                 'published_fishing_statistics_metadata': (PX, 24_000), 'asf': (ASF, 16_000)}
    with ThreadPoolExecutor(max_workers=10) as pool:
        tasks = {k: pool.submit(read, *a) for k, a in auxiliary.items()}
        station_jobs = {c: pool.submit(station_collection, c) for c in ('station', 'observation')}
        result = {key: task.result() for key, task in tasks.items()}
        station_receipts = {key: job.result() for key, job in station_jobs.items()}
    body = {k: a[0] for k, a in result.items()}
    assert b'GCS_WGS_1984' in body['projection'] and len(body['index']) >= 108
    rows = attributes(body['attributes'])
    offsets = list(struct.iter_unpack('>II', body['index'][100:]))
    assert len(offsets) == len(rows)
    item, = json.loads(body['asf'])['feed']['entry']
    assert item['id'] == 'G2837299425-ASF'
    nums = [float(v) for v in item['polygons'][0][0].split()]
    burst = Polygon(zip(nums[1::2], nums[::2]))
    window = box(-50.65, 64.3, -50.05, 64.65)
    with ThreadPoolExecutor(max_workers=12) as pool:
        records = list(pool.map(lambda pair: precise_receipt(pair[0], window, pair[1]), zip(offsets, rows, strict=True)))
    # Reuse the same three chart anchors and corners from the HH admission.
    shared = runpy.run_path(str(COMMON))
    pilot, pilot_proof = read(shared['PILOT'], 30_000)
    port_chart, port_chart_proof = read(shared['PLAN'], 320_000)
    sites = shared['civil_chart'](pilot, port_chart)
    charted_ice = [(i+1, record['attributes'], g) for i, (record, g) in enumerate(records)
                   if g is not None and record['attributes']['POLY_TYPE'] == 'I']
    site_checks = {}
    for name, xy in sites.items():
        pg = transform(local_metres, Point(xy[0]))
        matches = [(i, a, g) for i, a, g in charted_ice if g.covers(Point(xy[0]))]
        nearest = min(((transform(local_metres, g).distance(pg)/1000, i) for i, _, g in charted_ice), default=None)
        site_checks[name] = {'overlap_ice_center': [i for i, _, _ in matches],
                             'n_points_in_ice_from_five': sum(any(g.covers(Point(p)) for _, _, g in charted_ice) for p in xy),
                             'nearest_ice_within_local_search_km_approx': round(nearest[0], 3) if nearest else None,
                             'nearest_record': nearest[1] if nearest else None}
    tide = PdfReader(BytesIO(body['tide_table']))
    tide_text = tide.pages[0].extract_text()
    assert '05:33' in tide_text and '18:11' in tide_text and 'UTC-2' in tide_text
    stats = ' '.join(unescape(re.sub('<[^>]*>', ' ', body['inspection_statistics'].decode())).split())
    assert 'Percentage of fishing fleet coverage*** 10,00% 15,50%' in stats
    surveillance = ' '.join(unescape(re.sub('<[^>]*>', ' ', body['surveillance_public_description'].decode())).split())
    assert '50 GRT / 90 GT' in surveillance and 'Certain vessels' in surveillance
    fields = [v['code'] for v in json.loads(body['published_fishing_statistics_metadata'])['variables']]
    assert fields == ['month', 'nation', 'fishing area', 'species', 'year']
    references = {k: a[1] for k, a in result.items()}
    references |= {'port_pilot': pilot_proof, 'port_chart': port_chart_proof}
    references['asf']['scientific_fields_sha256'] = sha256(json.dumps({k: item[k] for k in ('id', 'time_start', 'time_end', 'polygons')}, sort_keys=True).encode()).hexdigest()
    return {'native_selected_utc': [TIME_BEGIN, TIME_END], 'chart_valid_utc': CHART_TIME,
            'chart_time_after_radar_endpoints_seconds': hours(), 'ice_chart_no_vertex_level_observation_utc': True,
            'reference_receipts': references, 'dmi_inshore_station_query': station_receipts,
            'local_chart_query_bounds_wgs84': list(window.bounds), 'regional_records_catalogued': len(rows),
            'chart_record_probes': [r for r, _ in records],
            'local_ice_polygons': len(charted_ice), 'local_ice_polygons_intersecting_asf_burst': sum(g.intersects(burst) for _, _, g in charted_ice),
            'site_ice_checks': site_checks, 'published_fisheries_dimensions': fields,
            'public_fisheries_2024_observer_coverage_fraction': .155,
            'synchronous_vessel_features': 0, 'eligible_scoring_area_km2': 0}


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = run()
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(report, indent=2) + '\n')
