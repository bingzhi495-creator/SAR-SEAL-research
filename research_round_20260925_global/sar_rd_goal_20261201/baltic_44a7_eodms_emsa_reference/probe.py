"""Probe official historical 44A7 radar metadata and public maritime event schema."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import openpyxl
import requests


EODMS = 'https://eodms-sgdot.nrcan-rncan.gc.ca/search/collections'
CMR = 'https://cmr.earthdata.nasa.gov/search/granules.umm_json'
EMSA = 'https://emsa.europa.eu/we-do/digitalisation/maritime-monitoring/download/8250/4645/23.html'
COLLECTIONS = ('RCMImageProducts', 'Radarsat2RawProducts', 'rcm-ard', 'Sentinel-1')
DAY = '2024-10-26T00:00:00Z/2024-10-26T23:59:59Z'
CORE_FIELDS = (
    'SEQ_EVENTID', 'CENTER_LATITUDE', 'CENTER_LONGITUDE', 'SATELLITE',
    'FEEDBACK AVAILABLE', 'REPORT TYPE', 'OBSERVATION_METHOD',
)


def fetch(url, cap, params=None):
    with requests.get(url, params=params, timeout=(8, 15), stream=True,
                      auth=lambda request: request,
                      headers={'Accept-Encoding': 'identity'}) as response:
        raw = response.raw.read(cap + 1, decode_content=True)
        if response.status_code != 200 or len(raw) > cap:
            raise RuntimeError(f'HTTP {response.status_code}, bounded read {len(raw)} at {url}')
        return raw, {
            'url': response.url, 'status': response.status_code, 'read_bytes': len(raw),
            'sha256': sha256(raw).hexdigest(),
        }


def clock(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00'))


def iso(value):
    return value.isoformat().replace('+00:00', 'Z')


def mother():
    raw, receipt = fetch(CMR, 40_000, {'concept_id': 'G3275891210-ASF', 'page_size': 1})
    item, = json.loads(raw)['items']
    umm = item['umm']
    if '44A7' not in umm['GranuleUR']:
        raise ValueError('Unexpected mother product')
    coordinates = umm['SpatialExtent']['HorizontalSpatialDomain']['Geometry']['GPolygons'][0]['Boundary']['Points']
    lons = [point['Longitude'] for point in coordinates]
    lats = [point['Latitude'] for point in coordinates]
    extent = [min(lons), min(lats), max(lons), max(lats)]
    timed = umm['TemporalExtent']['RangeDateTime']
    start = clock(timed['BeginningDateTime'])
    end = clock(timed['EndingDateTime'])
    slack = timedelta(seconds=180)
    return {
        'nominal_bbox_wsen': extent,
        'nominal_utc': [iso(start), iso(end)],
        'day_utc': DAY,
        'window_utc': '/'.join([iso(start - slack), iso(end + slack)]),
        'source': receipt,
    }


def items(collection, date=None, bbox=None):
    parameters = {'limit': 2}
    if date:
        parameters['datetime'] = date
    if bbox:
        parameters['bbox'] = ','.join(map(str, bbox))
    raw, proof = fetch(f'{EODMS}/{collection}/items', 120_000, parameters)
    value = json.loads(raw)
    if value['type'] != 'FeatureCollection':
        raise ValueError('EODMS response is not a FeatureCollection')
    features = value['features']
    if value.get('numberReturned') != len(features):
        raise ValueError('Unexpected numberReturned in EODMS response')
    next_page = any(link['rel'] == 'next' for link in value.get('links', []))
    counts = {
        'returned': len(features), 'number_matched': value.get('numberMatched'),
        'has_next': next_page, 'asset_key_union': sorted({k for f in features for k in f.get('assets', {})}),
        'source': proof,
    }
    return features, counts


def eodms_one(collection, scene):
    def route(name, date, bbox):
        return name, items(collection, date, bbox)

    extent = scene['nominal_bbox_wsen']
    results = dict([
        route('global_same_day', DAY, None),
        route('bbox_same_day', DAY, extent),
        route('bbox_acquisition_margin180s', scene['window_utc'], extent),
    ])
    worldwide = results['global_same_day'][0]
    result = {key: record for key, (_, record) in results.items()}
    if not worldwide:
        _, result['global_all_dates_control'] = items(collection)
        return result
    first = worldwide[0]
    result['first_global_item'] = {
        'bbox_wsen': first['bbox'], 'datetime': first['properties']['datetime'],
    }
    return result


def events(extent):
    raw, source = fetch(EMSA, 3 * 1024 * 1024)
    with ZipFile(BytesIO(raw)) as archive:
        book_info, = [entry for entry in archive.infolist() if entry.filename.endswith('.xlsx')]
        if book_info.file_size > 1024 * 1024:
            raise ValueError('Workbook member exceeds audit cap')
        workbook_bytes = archive.read(book_info)
        member_names = archive.namelist()
    workbook = openpyxl.load_workbook(BytesIO(workbook_bytes), read_only=True, data_only=True)
    try:
        observations = workbook['CSN_Detections 2024']
        glossary = workbook['CSN_Detections_Metadata']
        entries = observations.values
        header = tuple(next(entries))
        if not set(CORE_FIELDS).issubset(header):
            raise ValueError('Unexpected event file fields')
        metadata = {}
        for row in glossary.values:
            key, value, *_ = tuple(cell for cell in row if cell is not None) + (None, None)
            if key and value:
                metadata[str(key).strip()] = str(value)
        counts = Counter()
        platforms = Counter()
        local_platforms = Counter()
        local_feedback = Counter()
        w, s, e, n = extent
        image_ids = set()
        local_image_ids = set()
        for cells in entries:
            row = dict(zip(header, cells))
            if not row[CORE_FIELDS[0]]:
                continue
            counts['event_rows'] += 1
            image_id = '_'.join(row['SEQ_EVENTID'].split('_')[:2])
            image_ids.add(image_id)
            lat, lon = row['CENTER_LATITUDE'], row['CENTER_LONGITUDE']
            platform = row['SATELLITE']
            platforms[platform] += 1
            if isinstance(lat, (float, int)) and isinstance(lon, (float, int)):
                counts['coordinates_present'] += 1
                if s <= lat <= n and w <= lon <= e:
                    counts['nominal_bbox_event_centres'] += 1
                    local_image_ids.add(image_id)
                    local_platforms[platform] += 1
                    local_feedback[str(row['FEEDBACK AVAILABLE'])] += 1
        return {
            'source': source, 'archive_members': member_names, 'worksheet_header': header,
            'catalogue_key_description': metadata['SEQ_EVENTID'],
            'counts': dict(counts), 'events_by_platform': dict(platforms),
            'distinct_image_sequence_ids_with_events': len(image_ids),
            'bbox_distinct_image_sequence_ids_with_events': len(local_image_ids),
            'bbox_events_by_platform': dict(local_platforms),
            'bbox_feedback': dict(local_feedback),
        }
    finally:
        workbook.close()


def verify(result):
    assert result['scene']['nominal_utc'] == ['2024-10-26T05:08:38.229000Z', '2024-10-26T05:09:10.628000Z']
    assert set(result['eodms']) == set(COLLECTIONS)
    for name, row in result['eodms'].items():
        for reg in ('bbox_same_day', 'bbox_acquisition_margin180s'):
            assert row[reg]['returned'] == 0 and not row[reg]['has_next'], (name, reg)
        if name in ('RCMImageProducts', 'Radarsat2RawProducts'):
            assert row['global_same_day']['returned'] == 2
            assert row['global_same_day']['has_next']
            assert clock(row['first_global_item']['datetime']).strftime('%Y-%m-%d') == '2024-10-26', name
    event = result['emsa_public_2024_events']
    assert sum(event['events_by_platform'].values()) == event['counts']['event_rows']
    assert sum(event['bbox_events_by_platform'].values()) == event['counts']['nominal_bbox_event_centres']
    assert sum(event['bbox_feedback'].values()) == event['counts']['nominal_bbox_event_centres']
    assert not any('time' in field.lower() or 'footprint' in field.lower() for field in event['worksheet_header'])
    assert result['new_scoring_area_km2'] == 0


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('receipts', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.verify:
        verify(json.loads(args.receipts.read_text(encoding='utf-8')))
        print('Verified metadata query controls and open workbook aggregates')
        return
    scene = mother()
    with ThreadPoolExecutor(5) as pool:
        jobs = {name: pool.submit(eodms_one, name, scene) for name in COLLECTIONS}
        emsa = pool.submit(events, scene['nominal_bbox_wsen'])
        result = {
            'scene': scene, 'eodms': {name: future.result() for name, future in jobs.items()},
            'emsa_public_2024_events': emsa.result(), 'new_scoring_area_km2': 0,
        }
    verify(result)
    args.receipts.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({**result['emsa_public_2024_events']['counts'],
                      'bbox_events': result['emsa_public_2024_events']['bbox_events_by_platform']}))


if __name__ == '__main__':
    main()


