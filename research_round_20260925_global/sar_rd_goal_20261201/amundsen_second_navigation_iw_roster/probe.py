"""Bounded query of a public second-level ship archive against all eligible public IW mothers."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import io
import json
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

import requests
from shapely.geometry import Point, box, shape
from shapely.ops import nearest_points


HERE = Path(__file__).resolve().parent
NAV = 'https://erddap.amundsenscience.com/erddap/tabledap/amundsen12447.csv'
PRODUCTS = 'https://catalogue.dataspace.copernicus.eu/odata/v1/Products'
DATASET_MIN = '2003-10-25T00:00:01Z'
DATASET_MAX = '2025-10-21T23:59:59Z'
DATASET_BOUNDS = (-172.577094, 44.2548048, -48.162657, 82.4181227)
NAV_LIMIT = 16 * 1024
META_LIMIT = 12 * 1024
PAD = timedelta(seconds=60)


def utc(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00')).astimezone(timezone.utc)


def stamp(value):
    return value.isoformat().replace('+00:00', 'Z')


def fetch(url, limit, **kwargs):
    with requests.Session() as session:
        session.trust_env = False
        with session.get(url, timeout=25, stream=True, allow_redirects=False, **kwargs) as response:
            body = response.raw.read(limit+1, decode_content=True)
            if len(body) > limit:
                raise ValueError('Public response exceeded its bound')
            return response.status_code, response.headers, body


def roster(path):
    index = json.loads(path.read_text())
    eligible = []
    for item in index['queries']:
        query = parse_qs(urlsplit(item['receipt']['url']).query)
        low, high = query['datetime'][0].split('/')
        bounds = map(float, query['bbox'][0].split(','))
        if (low <= DATASET_MAX and high >= DATASET_MIN and box(*DATASET_BOUNDS).intersects(box(*bounds))):
            eligible.append(item['source'])
    return len(index['queries']), sorted(eligible)


def distance_km(first, second):
    y1, y2 = radians(first.y), radians(second.y)
    delta_x = radians(first.x-second.x)
    half = sin((y1-y2)/2)**2+cos(y1)*cos(y2)*sin(delta_x/2)**2
    return 2*6371.0088*asin(sqrt(min(half, 1)))


def scene_access(source):
    result, _, raw = fetch(PRODUCTS, META_LIMIT, params={'$filter': f"Name eq '{source}.SAFE'",
                           '$select': 'Name,ContentDate,GeoFootprint', '$top': 4})
    products = json.loads(raw).get('value', [])
    if result != 200 or len(products) != 1:
        raise ValueError(f'No unique official catalogue record for {source[-4:]}')
    return products[0], len(raw)


def check(source):
    product, catalogue_bytes = scene_access(source)
    date = product['ContentDate']
    first, last = [utc(date[field]) for field in ('Start', 'End')]
    query = f'time,latitude,longitude,GPS&time>={stamp(first-PAD)}&time<={stamp(last+PAD)}'
    status, headers, raw = fetch(NAV+'?'+quote(query, safe=',&:'), NAV_LIMIT)
    if status == 200:
        reader = csv.DictReader(io.StringIO(raw.decode('utf-8')))
        next(reader)
        records = [(utc(row['time']), Point(float(row['longitude']), float(row['latitude'])), row['GPS']) for row in reader]
    elif status == 404 and b'nRows = 0' in raw:
        records = []
    else:
        raise ValueError(f'Unresolved data outcome for {source[-4:]} (HTTP {status})')
    nominal = shape(product['GeoFootprint'])
    strict = [(clock, point, gps) for clock, point, gps in records if first <= clock <= last]
    gaps = Counter((later[0]-earlier[0]).total_seconds() for earlier, later in zip(records, records[1:]))
    all_inside = sum(nominal.covers(point) for _, point, _ in records)
    strict_inside = sum(nominal.covers(point) for _, point, _ in strict)
    distance = min((distance_km(*nearest_points(point, nominal)) for _, point, _ in records), default=None)
    return {'source': source, 'official_scene_interval': date, 'cdse_metadata_bytes': catalogue_bytes,
            'navigation_status': status, 'navigation_response_bytes': len(raw), 'navigation_sha256': sha256(raw).hexdigest(),
            'zero_rows_explicit': status == 404, 'number_of_gps_records': len(records),
            'number_of_gps_records_within_catalogue_interval': len(strict),
            'intervals_seconds_and_counts': dict(sorted(gaps.items())), 'position_sources': dict(Counter(gps for _, _, gps in records)),
            'gps_records_inside_nominal_footprint_expanded_time': all_inside,
            'gps_records_inside_nominal_footprint_strict_time': strict_inside,
            'closest_catalogue_footprint_km_approx': round(distance, 3) if distance is not None else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE/'receipt.json')
    parser.add_argument('--roster', type=Path, default=HERE.parent/'rfinject_full_optical_catalogue_join'/'earth_search.json')
    args = parser.parse_args()
    n, eligible = roster(args.roster)
    if len(eligible) > 9:
        raise ValueError('Preselection exceeded nine ordinary metadata/GPS reads')
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(check, eligible))
    output = {'roster_count': n, 'metadata_bounds': DATASET_BOUNDS, 'metadata_time_range': [DATASET_MIN, DATASET_MAX],
              'eligible_mother_count': len(eligible), 'expanded_time_seconds_each_side': int(PAD.total_seconds()),
              'navigation_query_bytes_total': sum(row['navigation_response_bytes'] for row in results),
              'positive_nominal_time_space_pairs': sum(row['gps_records_inside_nominal_footprint_strict_time'] > 0 for row in results),
              'echo_bytes_reopened': 0, 'results': results}
    args.output.write_text(json.dumps(output, sort_keys=True, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
