"""Bounded public CEDA and RFInject screen against the published Piraeus AIS coverage."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
from pathlib import Path
from struct import unpack_from
from urllib.parse import urlsplit
import json
import re
import sys
import zipfile

import requests
from shapely.geometry import Polygon, box

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'harbor_piraeus_brest_actual_ais_admission'))
from stream import RemoteZip

AIS = 'https://zenodo.org/records/6323416/files/geodata.zip'
AIS_COVERAGE = 'spatial_coverage/spatial_coverage.shp'
LEGACY_BOX = (22.0, 36.9, 25.0, 38.5)
START, END = date(2017, 5, 9), date(2019, 12, 26)
CEDA = 'https://data.ceda.ac.uk/neodc/sentinel1a/data/IW/L0_RAW/'
HF = 'https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree'
CMR = 'https://cmr.earthdata.nasa.gov/search/granules.json'
COLLECTIONS = {'S1A': 'C1214470561-ASF', 'S1B': 'C1327985647-ASF'}


def metadata(url, cap, params=None):
    with requests.get(url, params=params, headers={'Accept-Encoding': 'identity'},
                      stream=True, timeout=(8, 15)) as response:
        response.raise_for_status()
        data = response.raw.read(cap + 1, decode_content=True)
        assert len(data) <= cap
        receipt = {'url': response.url, 'status': response.status_code, 'bytes': len(data),
                   'sha256': sha256(data).hexdigest()}
        return json.loads(data), receipt, response.headers


def coverage():
    archive = RemoteZip(AIS)
    with zipfile.ZipFile(archive) as zip_data:
        entry = zip_data.getinfo(AIS_COVERAGE)
        assert entry.file_size < 800_000
        layer = zip_data.read(entry)
        crs = zip_data.read('spatial_coverage/spatial_coverage.prj')
    assert b'GCS_WGS_1984' in crs and unpack_from('<I', layer, 32)[0] == 5
    bounds = unpack_from('<4d', layer, 36)
    offset = 100
    polygons = 0
    while offset < len(layer):
        number, size = unpack_from('>II', layer, offset)
        assert number == polygons + 1 and unpack_from('<I', layer, offset + 8)[0] == 5
        offset += 8 + 2 * size
        polygons += 1
    assert offset == len(layer) and polygons == 76
    assert box(*LEGACY_BOX).covers(box(*bounds))
    return bounds, {'archive': AIS, 'member': AIS_COVERAGE, 'records': polygons,
                    'bounds': list(bounds), 'inside_earlier_bbox': True, 'crs': 'EPSG:4326',
                    'member_crc_verified': True, 'member_sha256': sha256(layer).hexdigest(),
                    'received_bytes': archive.received, 'requests': archive.requests}


def ceda_list(path):
    rows, receipt, _ = metadata(CEDA + path, 800_000, {'json': ''})
    return rows['items'], receipt


def cmr_search(params):
    data, receipt, headers = metadata(CMR, 150_000, params)
    rows = data['feed']['entry']
    assert len(rows) == int(headers['CMR-Hits']) < params['page_size']
    return rows, receipt


def polygon(entry):
    lon_lat = [float(value) for value in entry['polygons'][0][0].split()]
    science = Polygon(list(zip(lon_lat[1::2], lon_lat[::2])))
    assert science.is_valid
    return science


def ceda_delivery(url):
    assert urlsplit(url).hostname == 'dap.ceda.ac.uk'
    with requests.get(url, stream=True, allow_redirects=False, timeout=(8, 15),
                      headers={'Accept-Encoding': 'identity', 'Range': 'bytes=0-31'}) as response:
        body = response.raw.read(32)
        return {'url': url, 'status': response.status_code, 'bytes_read_max_32': len(body),
                'range': response.headers.get('Content-Range'),
                'zip_prefix': body.startswith(b'PK\x03\x04'),
                'redirect_host': urlsplit(response.headers.get('Location', '')).hostname}


def ceda(bounds):
    years, root = ceda_list('')
    year_names = [row['name'] for row in years if row['type'] == 'dir']
    assert year_names == ['2018', '2019']
    months, year_2018 = ceda_list('2018/')
    empty, year_2019 = ceda_list('2019/')
    month_names = [row['name'] for row in months if row['type'] == 'dir']
    assert month_names == ['11'] and not empty
    days, november = ceda_list('2018/11/')
    day_paths = ['2018/11/' + row['name'] + '/' for row in days if row['type'] == 'dir']
    assert day_paths == [f'2018/11/{day:02d}/' for day in range(1, 5)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        subtrees = list(pool.map(ceda_list, day_paths))
    listings = {}
    totals = {}
    catalogue_reads = {}
    for path, (items, receipt) in zip(day_paths, subtrees):
        archives = {row['name'].removesuffix('.zip'): row for row in items if row['name'].endswith('.zip')}
        assert len(archives) == sum(row['name'].endswith('.zip') for row in items)
        listings.update(archives)
        totals[path] = {'zip_count': len(archives),
                        'on_tape': sum(row['location'] in (['on_tape'], 'on_tape') for row in archives.values())}
        catalogue_reads[path] = receipt
    assert len(listings) == sum(total['zip_count'] for total in totals.values())
    candidates, region = cmr_search({'collection_concept_id': COLLECTIONS['S1A'],
                                     'temporal': '2018-11-01T00:00:00Z,2018-11-04T23:59:59Z',
                                     'bounding_box': ','.join(map(str, bounds)), 'page_size': 30})
    published_matches = []
    for item in candidates:
        name = item['producer_granule_id']
        assert '_IW_' in name
        _, orbit, datatake, _ = name.rsplit('_', 3)
        suffix = f'_{orbit}_{datatake}_'
        published_matches.append({'cmr_id': item['id'], 'product': name, 'time_start': item['time_start'],
                                  'time_stop': item['time_end'], 'bounds_intersect': polygon(item).intersects(box(*bounds)),
                                  'ceda_exact': name in listings,
                                  'ceda_same_datatake': sorted(n for n in listings if suffix in n)})
    control, = [row for name, row in listings.items() if name.endswith('_02AC98_0743')]
    return {'official_dataset': 'https://catalogue.ceda.ac.uk/uuid/76202b367af44b82a1c7ba1d1a39e7b9/',
            'root': root, 'year_2018': year_2018, 'year_2019': year_2019, 'november': november,
            'listed_days': day_paths, 'daily_listings': catalogue_reads, 'daily_archive_counts': totals,
            'total_archives': len(listings), 'time_space_query': region, 'footprint_candidates': published_matches,
            'anonymous_off_target_archive_control': ceda_delivery(control['download'])}


RF_NAME = re.compile(r'^(s1[abc])-iw-raw-s-v[hv]-(\d{8}t\d{6})-(\d{8}t\d{6})-(\d{6})-([0-9a-f]{6})\.zarr$')


def rf_geom(key, bounds):
    name, (sat, start, end, orbit, datatake) = key
    sat = sat.upper()
    rows, receipt = cmr_search({'collection_concept_id': COLLECTIONS[sat],
                                'producer_granule_id': f'{sat}_IW_RAW__*_{start.upper()}_{end.upper()}_{orbit}_{datatake.upper()}_*',
                                'options[producer_granule_id][pattern]': 'true', 'page_size': 10})
    item, = rows
    geometry = polygon(item)
    return {'rf_path': name, 'cmr': receipt, 'cmr_id': item['id'], 'product': item['producer_granule_id'],
            'bounds': list(geometry.bounds), 'intersection_actual_coverage_bbox': geometry.intersects(box(*bounds)),
            'intersection_earlier_bbox': geometry.intersects(box(*LEGACY_BOX))}


def rfinject(bounds):
    assets, receipt, headers = metadata(HF, 90_000, {'recursive': 'false', 'limit': 1000})
    assert 'Link' not in headers
    dirs = [item['path'] for item in assets if item['type'] == 'directory']
    timed = []
    for path in dirs:
        first_time = re.search(r'-(\d{8})t\d{6}-', path)
        assert first_time, path
        timestamp = first_time[1]
        date_ = date(int(timestamp[:4]), int(timestamp[4:6]), int(timestamp[6:]))
        if START <= date_ <= END:
            path_name = RF_NAME.fullmatch(path)
            assert path_name is not None, path
            timed.append((path, path_name.groups()))
    with ThreadPoolExecutor(max_workers=5) as pool:
        hits = list(pool.map(lambda key: rf_geom(key, bounds), timed))
    return {'index': receipt, 'public_directories': len(dirs), 'temporal_matches': len(hits), 'records': hits,
            'actual_coverage_bbox_hits': sum(row['intersection_actual_coverage_bbox'] for row in hits)}


def run():
    bounds, ais = coverage()
    with ThreadPoolExecutor(max_workers=2) as pool:
        ceda_job = pool.submit(ceda, bounds)
        rf_job = pool.submit(rfinject, bounds)
        return {'coverage': ais, 'ceda': ceda_job.result(), 'rfinject': rf_job.result(),
                'raw_science_bytes_read': 0, 'ais_trajectory_rows_read': 0, 'formal_scored_area_km2': 0}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE / 'receipt.json')
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(), indent=2, sort_keys=True) + '\n', encoding='utf-8')
