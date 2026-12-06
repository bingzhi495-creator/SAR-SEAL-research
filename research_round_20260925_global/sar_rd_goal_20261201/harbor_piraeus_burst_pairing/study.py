"""Replay the two public Piraeus RAW/SLC-burst catalogue joins."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from math import radians, sin
from pathlib import Path
import hashlib
import json
import sys
from urllib.parse import urlencode, urlsplit

from shapely.geometry import Polygon, box
from shapely.ops import transform

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / 'harbor_piraeus_brest_actual_ais_admission'
sys.path.insert(0, str(PRIOR))
from catalogue import cdse_range, range_receipt
from stream import fetch

SEARCH = 'https://cmr.earthdata.nasa.gov/search/'
BURST_COLLECTION = 'C2709161906-ASF'
PORT = box(23.47, 37.84, 23.67, 38.00)
EARTH_RADIUS_KM = 6371.0088
RAW_KEYS = '2019-12-03', '2019-12-09'
CASES = {
    RAW_KEYS[0]: {
        'datatake': ['S1A', '030179', '0372E1'],
        'old_raw': 'G1663775375-ASF',
        'selected_raw': 'G1663776793-ASF',
        'main_burst': '007_013737_IW1',
        'search': '2019-12-03T04:31:24Z,2019-12-03T04:32:38Z',
        'pass': 'descending',
    },
    RAW_KEYS[1]: {
        'datatake': ['S1A', '030274', '03762F'],
        'old_raw': 'G1666391016-ASF',
        'selected_raw': 'G1666391016-ASF',
        'main_burst': '102_217163_IW2',
        'search': '2019-12-09T16:23:15Z,2019-12-09T16:24:13Z',
        'pass': 'ascending',
    },
}


def time_utc(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00'))


def window(umm):
    times = umm['TemporalExtent']['RangeDateTime']
    return [times['BeginningDateTime'], times['EndingDateTime']]


def datatake(name):
    components = name.split('_')
    return [components[0], *components[-3:-1]]


def area(geometry):
    # Cylindrical equal-area on a sphere, using the published polygon vertices.
    def to_km(lon, lat, z=None):
        return EARTH_RADIUS_KM * radians(lon - 23.57), EARTH_RADIUS_KM * sin(radians(lat))

    return round(transform(to_km, geometry).area, 6)


def footprint(umm):
    polygons = umm['SpatialExtent']['HorizontalSpatialDomain']['Geometry']['GPolygons']
    assert len(polygons) == 1
    points = [(p['Longitude'], p['Latitude']) for p in polygons[0]['Boundary']['Points']]
    polygon = Polygon(points)
    assert polygon.is_valid
    return polygon


def request(url):
    data, status, _ = fetch(url, 300_000)
    assert status == 200
    receipt = {'url': url, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
    return json.loads(data), receipt


def raw_probe(umm):
    official, = [item['URL'] for item in umm['RelatedUrls'] if item['Type'] == 'GET DATA']
    archive = urlsplit(official)
    assert archive.hostname == 'datapool.asf.alaska.edu'
    # Inspect the official catalog link and its first public ASF host. Stop at authentication.
    first = range_receipt(official)
    public_delivery = None
    if first['redirect_host'] == 'sentinel1.asf.alaska.edu':
        public_delivery = range_receipt('https://sentinel1.asf.alaska.edu' + archive.path)
    cdse = cdse_range({'product': umm['GranuleUR'].removesuffix('-RAW')})
    return {'range_requested': 'bytes=0-31', 'asf_catalogue_link': first,
            'asf_public_delivery': public_delivery, 'cdse': cdse}


def overlap(first, second):
    a, b = map(time_utc, first)
    c, d = map(time_utc, second)
    return round(max(0.0, (min(b, d) - max(a, c)).total_seconds()), 6)


def study_case(item):
    date, case = item
    query = urlencode({'collection_concept_id': BURST_COLLECTION, 'temporal': case['search'],
                       'bounding_box': ','.join(map(str, PORT.bounds)), 'page_size': 75})
    rows, receipt = request(SEARCH + 'granules.umm_json?' + query)
    assert rows['hits'] == len(rows['items']) < 75
    raw = {}
    geometries = {}
    for concept in dict.fromkeys((case['old_raw'], case['selected_raw'])):
        umm, source = request(SEARCH + 'concepts/' + concept + '.umm_json')
        assert datatake(umm['GranuleUR']) == case['datatake']
        geometries[concept] = footprint(umm)
        raw[concept] = {'catalogue': source, 'product': umm['GranuleUR'], 'utc': window(umm),
                        'covers_port_box': geometries[concept].covers(PORT)}
        if date == RAW_KEYS[0] and concept == case['selected_raw']:
            raw[concept]['anonymous_probe'] = raw_probe(umm)
    by_burst = {}
    science_geometries = {}
    for row in rows['items']:
        umm = row['umm']
        parent, = umm['InputGranules']
        if datatake(parent) != case['datatake']:
            continue
        attributes = {a['Name']: a['Values'][0] for a in umm['AdditionalAttributes']}
        key = attributes['BURST_ID_FULL']
        polar = attributes['POLARIZATION']
        burst_window = window(umm)
        selected_overlap = geometries[case['selected_raw']].intersection(footprint(umm)).intersection(PORT)
        if selected_overlap.area == 0:
            continue
        scene = by_burst.setdefault(key, {
            'slc_parent': parent, 'utc': burst_window,
            'azimuth_time_attribute_utc': attributes['AZIMUTH_TIME'] + 'Z',
            'intersection_port_raw_burst_km2': area(selected_overlap),
            'overlap_with_old_raw_seconds': overlap(burst_window, raw[case['old_raw']]['utc']),
            'overlap_with_selected_raw_seconds': overlap(burst_window, raw[case['selected_raw']]['utc']),
            'polarization_concept_ids': {},
        })
        assert scene['utc'] == burst_window and polar not in scene['polarization_concept_ids']
        scene['polarization_concept_ids'][polar] = row['meta']['concept-id']
        if polar == 'VH':
            science_geometries[key] = selected_overlap
    assert set(science_geometries) == set(by_burst)
    assert all(set(b['polarization_concept_ids']) == {'VH', 'VV'} for b in by_burst.values())
    main = by_burst[case['main_burst']]
    assert max(by_burst, key=lambda k: by_burst[k]['intersection_port_raw_burst_km2']) == case['main_burst']
    a, b = map(time_utc, main['utc'])
    assert main['overlap_with_selected_raw_seconds'] == (b - a).total_seconds()
    return date, {
        'datatake': case['datatake'], 'pass': case['pass'], 'catalogue': receipt, 'hits': rows['hits'],
        'old_raw': case['old_raw'], 'selected_raw': case['selected_raw'], 'raw': raw,
        'selected_burst': case['main_burst'], 'distinct_physical_burst_count': len(by_burst),
        'bursts': by_burst,
    }, science_geometries


def study():
    with ThreadPoolExecutor(max_workers=2) as pool:
        computed = list(pool.map(study_case, CASES.items()))
    result = {'cases': {date: info for date, info, _ in computed},
              'port_bbox_wgs84': list(PORT.bounds), 'port_bbox_km2_approx': area(PORT),
              'area_definition': 'CMR geometry with land included. Equal-area sphere polygon approximation.',
              'formal_scored_area_km2': 0, 'tested_detection_outputs': False}
    return result, {date: polygons for date, _, polygons in computed}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE / 'catalogue.json')
    args = parser.parse_args()
    records, _ = study()
    args.out.write_text(json.dumps(records, indent=2, sort_keys=True) + '\n', encoding='utf-8')
