"""Check whether public civil observations overlap anonymous Sentinel-1 IW RAW."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import csv
import io
import json
import re

import requests
from shapely.geometry import Polygon, box, shape

HERE = Path(__file__).resolve().parent
HAXR = 'https://zenodo.org/api/records/19824555'
FILES = 'https://zenodo.org/records/19824555/files/'
HF = 'https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree'
CMR = 'https://cmr.earthdata.nasa.gov/search/granules.json'
CDSE = 'https://catalogue.dataspace.copernicus.eu/odata/v1/Products'
COLLECTIONS = {'S1A': 'C1214470561-ASF', 'S1B': 'C1327985647-ASF', 'S1C': 'C3486496642-ASF'}
HAMBURG = box(9.3, 53.2, 10.6, 53.95)
PRODUCT = re.compile(r'^(s1[abc])-iw-raw-[a-z]+-[hv]{2}-(\d{8}t\d{6})-(\d{8}t\d{6})-(\d{6})-([0-9a-f]{6})\.zarr$')
ALTERNATIVES = {
    'harbor_urban_tracking': ('https://www.nature.com/articles/s41597-026-07488-6',
                              b'July 17 and July 19, 2024', ('20240717', '20240719')),
    'mit_boston_harbor': ('https://seagrant.mit.edu/auvlab-datasets-marine-perception-2-3/',
                         b'2022/11/07', ('20221107',)),
    'st_andrews_11_ports': ('https://research-portal.st-andrews.ac.uk/p/en/datasets/ais-data-from-11-ports-around-the-globe',
                           b'31st of October 2023', ()),
}


def read(url, cap, params=None, byte_range=None):
    headers = {'Accept-Encoding': 'identity'}
    if byte_range is not None:
        headers['Range'] = byte_range
    with requests.get(url, params=params, headers=headers, stream=True, timeout=(8, 18)) as response:
        response.raise_for_status()
        data = response.raw.read(cap + 1, decode_content=True)
        if len(data) > cap:
            raise ValueError(f'Response exceeds approved metadata or range length: {url}')
        receipt = {'url': url, 'status': response.status_code, 'bytes': len(data), 'sha256': sha256(data).hexdigest(),
                   'range': response.headers.get('Content-Range')}
        return data, receipt, response.headers


def haxr():
    response, source, _ = read(HAXR, 70_000)
    record = json.loads(response)
    item = {asset['key']: asset for asset in record['files']}
    manifest_content, manifest_receipt, _ = read(item['manifest.json']['links']['self'], 30_000)
    assert len(manifest_content) == item['manifest.json']['size']
    manifest = json.loads(manifest_content)
    assert set(manifest) == {'stations', 'chunks'} and set(manifest['stations']) == {'name'}
    expected_keys = {'station', 'split_hour_utc', 'radar', 'ais'}
    assert all(set(chunk) == expected_keys for chunk in manifest['chunks'])
    hours = sorted({chunk['split_hour_utc'] for chunk in manifest['chunks']})
    assert hours == [8, 9, 11]
    stations, stations_receipt, _ = read(FILES + 'stations.csv', 512, byte_range='bytes=0-511')
    station_rows = csv.DictReader(io.StringIO(stations.decode('utf-8-sig')))
    station_count = len(list(station_rows))
    assert station_count == 13
    assert len(manifest['chunks']) == station_count * len(hours)
    ais, ais_receipt, _ = read(FILES + 'altona_08-UTC.csv', 4096, byte_range='bytes=0-4095')
    radar, radar_receipt, _ = read(FILES + 'altona_08-UTC.hdf5', 4096, byte_range='bytes=0-4095')
    assert radar.startswith(b'\x89HDF\r\n\x1a\n')
    assert ais_receipt['status'] == radar_receipt['status'] == stations_receipt['status'] == 206
    assert len(ais) == len(radar) == 4096
    return {'record': source, 'version': record['metadata']['version'],
            'license': record['metadata']['license']['id'], 'file_count': len(item),
            'manifest': manifest_receipt, 'manifest_fields': sorted(manifest), 'manifest_chunks': len(manifest['chunks']),
            'manifest_chunk_fields': sorted(expected_keys), 'utc_chunk_hours': hours,
            'stations': stations_receipt, 'station_fields': station_rows.fieldnames,
            'stations_count': station_count, 'ais_sample_receipt': ais_receipt,
            'ais_sample_fields': ais.decode('utf-8-sig').splitlines()[0].split(','),
            'radar_sample_receipt': radar_receipt, 'hdf5_signature_verified': True,
            'absolute_acquisition_date_field_in_manifest_or_sample_tables': False,
            'wgs84_anchor_field_in_manifest_or_sample_tables': False}


def source_inventory():
    raw, source, headers = read(HF, 90_000, {'recursive': 'false', 'limit': 1000})
    assert 'Link' not in headers
    seen = []
    for item in json.loads(raw):
        if item['type'] == 'directory':
            match = PRODUCT.fullmatch(item['path'])
            assert match is not None, item['path']
            seen.append((item['path'], *match.groups()))
    assert len(seen) == len(set(seen)) == 145
    return seen, source


def raw_geometry(item):
    key, sat, start, stop, orbit, datatake = item
    sat = sat.upper()
    term = f'{start.upper()}_{stop.upper()}_{orbit}_{datatake.upper()}'
    body, source, headers = read(CMR, 80_000, {
        'collection_concept_id': COLLECTIONS[sat], 'producer_granule_id': f'{sat}_IW_RAW__*_{term}_*',
        'options[producer_granule_id][pattern]': 'true', 'page_size': 10,
    })
    items = json.loads(body)['feed']['entry']
    assert len(items) == int(headers['CMR-Hits'])
    if items:
        row, = items
        coordinates = [float(value) for value in row['polygons'][0][0].split()]
        geometry = Polygon(list(zip(coordinates[1::2], coordinates[::2])))
        product = row['producer_granule_id']
        concept = row['id']
    else:
        assert sat == 'S1C' and term.endswith('_002CF3')
        body, source, _ = read(CDSE, 45_000, {
            '$filter': f"Collection/Name eq 'SENTINEL-1' and contains(Name,'{term}') and contains(Name,'_RAW_')",
            '$select': 'Id,Name,GeoFootprint',
        })
        row, = json.loads(body)['value']
        geometry = shape(row['GeoFootprint'])
        product = row['Name']
        concept = row['Id']
    assert geometry.is_valid and term in product
    return {'rf_path': key, 'name': product, 'concept': concept, 'source': source, 'bbox': list(geometry.bounds),
            'intersects_hamburg_region': geometry.intersects(HAMBURG)}


def interval(item):
    first, last = item[2:4]
    return (datetime.strptime(time, '%Y%m%dt%H%M%S') for time in (first, last))


def screen(source_list, hours):
    paths = []
    day_counts = Counter()
    for item in source_list:
        start, stop = interval(item)
        day_counts[start.strftime('%Y%m%d')] += 1
        assert start.date() == stop.date()
        if any(start.hour <= hour <= stop.hour for hour in hours):
            paths.append(item)
    october = [item for item in source_list if item[2].startswith('202310')]
    with ThreadPoolExecutor(max_workers=6) as pool:
        roi_checks = list(pool.map(raw_geometry, paths + october))
    return paths, october, roi_checks, day_counts


def main():
    with ThreadPoolExecutor(max_workers=5) as pool:
        archive_job = pool.submit(haxr)
        raw_job = pool.submit(source_inventory)
        pages = {name: pool.submit(read, data[0], 540_000) for name, data in ALTERNATIVES.items()}
        archive = archive_job.result()
        sources, index = raw_job.result()
        paths, october, geometries, days = screen(sources, archive['utc_chunk_hours'])
        other = {}
        for name, (_url, phrase, records) in ALTERNATIVES.items():
            response, receipt, _ = pages[name].result()
            assert phrase in response
            other[name] = {'source': receipt, 'day_matches': {day: days[day] for day in records}}
        other['st_andrews_11_ports']['all_oct_2023_candidate_raw'] = geometries[len(paths):]
    matched = geometries[:len(paths)]
    return {'haxr': archive, 'raw_registry': index, 'raw_directory_count': len(sources), 'haxr_utc_hour_candidates': matched,
            'hamburg_screen_box_wgs84': list(HAMBURG.bounds),
            'haxr_hour_and_hamburg_hits': sum(geo['intersects_hamburg_region'] for geo in matched),
            'dated_alternatives': other, 'new_qualified_reference_pairs': 0, 'formal_scored_area_km2': 0,
            'raw_iw_scientific_bytes_downloaded': 0, 'individual_ais_rows_saved': False}


if __name__ == '__main__':
    result = main()
    (HERE / 'receipt.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
                                      encoding='utf-8')
