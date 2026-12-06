import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
import re

from bs4 import BeautifulSoup
import fitz
import requests
from shapely.geometry import Point, Polygon


IMO = ('https://wwwcdn.imo.org/localresources/en/OurWork/Security/Documents/'
       'Piracy%20monthly%20report%20September%202020.pdf')
BAIRD = ('https://www.bairdmaritime.com/shipping/boxships/'
         'pirates-kidnap-two-from-reefer-ship-off-nigeria')
HISTORIAN = 'https://www.marhisdata.nl/schip?id=9281'
CMR = 'https://cmr.earthdata.nasa.gov/search/granules.json'
SLC_ID = 'G1939428191-ASF'
COLLECTION_IDS = {
    'S1A_RAW': 'C1214470561-ASF', 'S1B_RAW': 'C1327985647-ASF',
    'S1A_SLC': 'C1214470488-ASF', 'S1B_SLC': 'C1327985661-ASF',
    'S1A_DP_GRD_HIGH': 'C1214470533-ASF', 'S1B_DP_GRD_HIGH': 'C1327985645-ASF',
}
WINDOWS = {
    'observation_plus_minus_five_minutes': ('2020-09-08T05:25:00Z', '2020-09-08T05:35:00Z'),
    'observation_utc_day': ('2020-09-08T00:00:00Z', '2020-09-09T00:00:00Z'),
    'target_date_same_point_positive_control': ('2020-09-10T05:25:00Z', '2020-09-10T05:35:00Z'),
}


def bounded_read(url, max_bytes, params=None):
    with requests.Session() as session:
        session.auth = lambda request: request
        with session.get(url, params=params, timeout=(10, 18), stream=True,
                         allow_redirects=False) as response:
            if response.status_code != 200:
                raise RuntimeError(f'Public source HTTP {response.status_code}')
            data = bytearray()
            for chunk in response.iter_content(16384):
                data.extend(chunk)
                if len(data) > max_bytes:
                    raise RuntimeError('Public-source read exceeded its byte budget')
            return bytes(data), dict(response.headers)


def checked_match(pattern, source):
    match = re.search(pattern, source, flags=re.IGNORECASE | re.DOTALL)
    if match is None:
        raise ValueError('Expected historical archive field unavailable')
    return match


def read_imo():
    data, _ = bounded_read(IMO, 200_000)
    with fitz.open(stream=data, filetype='pdf') as pdf:
        page_text = [page.get_text() for page in pdf]
    text = '\n'.join(page_text)
    match = checked_match(
        r'(\d{2}/\d{2}/2020)\s+(\d{2}:\d{2}) UTC\s+WEST AFRICA\s+[^0-9].{1,120}?'
        r'(\d{2})[^\d\r\n]+(\d{2}\.\d{2})\s*\x27\s*N\s+'
        r'(\d{3})[^\d\r\n]+(\d{2}\.\d{2})\s*\x27\s*E', text)
    date, time, lat_deg, lat_min, lon_deg, lon_min = match.groups()
    timestamp = datetime.strptime(f'{date} {time}', '%d/%m/%Y %H:%M').replace(tzinfo=timezone.utc)
    point = Point(int(lon_deg) + float(lon_min) / 60, int(lat_deg) + float(lat_min) / 60)
    count = len(re.findall(r'\bWEST AFRICA\b', text))
    if count != 1:
        raise ValueError('West Africa archive record no longer unique')
    return timestamp, point, {'pages': len(page_text), 'west_africa_rows': count,
                              'observation_utc': timestamp.isoformat().replace('+00:00', 'Z'),
                              'bytes': len(data)}


def read_baird():
    data, _ = bounded_read(BAIRD, 900_000)
    text = BeautifulSoup(data, 'html.parser').get_text(' ', strip=True)
    checked_match(r'11 Sep 2020', text)
    checked_match(r'currently berthed at Lagos after having arrived there at \d{2}:\d{2} '
                  r'on Wednesday, September 9', text)
    return {'publication_date': '2020-09-11', 'reported_berthing_date': '2020-09-09',
            'berthing_utc_zone_stated_in_sentence': False, 'bytes': len(data)}


def read_historian():
    data, _ = bounded_read(HISTORIAN, 110_000)
    text = BeautifulSoup(data, 'html.parser').get_text(' ', strip=True)
    position = checked_match(r'2020-09-08.{0,220}?positie (\d{2})\.(\d{2})\.(\d{2}) NB en '
                             r'(\d{3})\.(\d{2})\.(\d{2}) OL', text)
    checked_match(r'18-09-2020.{0,130}?vertrokken van Lagos', text)
    yd, ym, ys, xd, xm, xs = map(int, position.groups())
    point = Point(xd + xm / 60 + xs / 3600, yd + ym / 60 + ys / 3600)
    return point, {'reported_departure_date': '2020-09-18', 'bytes': len(data)}


def cmr(params):
    data, headers = bounded_read(CMR, 55_000, params)
    entries = json.loads(data)['feed']['entry']
    headers_lower = {name.lower(): value for name, value in headers.items()}
    return entries, int(headers_lower['cmr-hits']), len(data)


def query_point(point, window):
    entries, hits, size = cmr({'collection_concept_id[]': list(COLLECTION_IDS.values()),
                               'temporal': ','.join(window), 'point': f'{point.x},{point.y}',
                               'page_size': 15})
    if len(entries) != hits:
        raise ValueError('CMR result exceeds the recorded response cap')
    products = []
    for entry in entries:
        identifier = entry['producer_granule_id']
        mission, _, family = identifier.split('_', 3)[:3]
        datatake = identifier.split('_')[-2]
        products.append({'family': family, 'mission': mission, 'datatake': datatake,
                         'concept_id': entry['id'], 'utc': [entry['time_start'], entry['time_end']]})
    return {'http': 200, 'utc_window': window, 'matches': hits,
            'distinct_datatakes': len({(product['mission'], product['datatake']) for product in products}),
            'products': sorted(products, key=lambda product: product['family']), 'bytes': size}


def distance_m(first, second):
    angle = (sin(radians(second.y - first.y) / 2) ** 2 + cos(radians(first.y))
             * cos(radians(second.y)) * sin(radians(second.x - first.x) / 2) ** 2)
    return 2 * 6_371_008.8 * asin(sqrt(angle))


def run():
    with ThreadPoolExecutor(max_workers=6) as pool:
        imo = pool.submit(read_imo)
        baird = pool.submit(read_baird)
        historian = pool.submit(read_historian)
        target = pool.submit(cmr, {'concept_id': SLC_ID})
        observation, first_point, imo_receipt = imo.result()
        queries = {name: pool.submit(query_point, first_point, window) for name, window in WINDOWS.items()}
        second_point, historian_receipt = historian.result()
        entries, hits, archive_bytes = target.result()
        if hits != 1 or len(entries) != 1 or entries[0]['id'] != SLC_ID:
            raise ValueError('Target SLC catalog product must identify exactly one record')
        entry = entries[0]
        polygons = []
        for group in entry['polygons']:
            if len(group) != 1:
                raise ValueError('Unexpected CMR polygon ring layout')
            values = list(map(float, group[0].split()))
            polygons.append(Polygon(zip(values[1::2], values[::2])))
        seconds = (datetime.fromisoformat(entry['time_start'].replace('Z', '+00:00'))
                   - observation).total_seconds()
        return {
            'sources': {'imo': IMO, 'baird': BAIRD, 'maritime_history_foundation': HISTORIAN, 'nasa_cmr': CMR},
            'historical_reports': {
                'imo': imo_receipt, 'baird': baird.result(), 'historian': historian_receipt,
                'same_referenced_event_count': 1, 'same_event_coordinate_encodings_separation_m':
                round(distance_m(first_point, second_point), 1),
                'coordinate_source_independence_verified': False},
            'target_slc': {'concept_id': SLC_ID, 'utc': [entry['time_start'], entry['time_end']],
                           'both_historical_point_encodings_in_nominal_polygon':
                           all(any(polygon.covers(point) for polygon in polygons)
                               for point in (first_point, second_point)),
                           'imo_observation_precedes_target_start_seconds': seconds,
                           'cmr_response_bytes': archive_bytes},
            'cmr_collections': COLLECTION_IDS,
            'reverse_point_queries': {name: query.result() for name, query in queries.items()},
            'confirmed_vessel_reference_at_target_utc': 0,
            'number_of_credited_rd_detections': 0,
            'records_retained': {'individual_ship_records': 0, 'individual_coordinates': 0,
                                 'sar_or_rd_payload_bytes': 0},
        }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Bounded retrospective archive and radar metadata check.')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
