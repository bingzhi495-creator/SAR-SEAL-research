"""Test public aerial boat census coverage against RFInject mother products."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date, datetime
from hashlib import sha256
from io import BytesIO, TextIOWrapper
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree
from zipfile import ZipFile

import requests
from shapely.geometry import box
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'sarfish_holdout_honduras_reference'))
from probe import parse, registry


DFO = 'https://api-proxy.edh-cde.dfo-mpo.gc.ca/catalogue/records/9c8cf8a6-7c19-450a-88be-3a1d3ce61677/attachments/'
MEDOBS = 'https://plateforme.medtrix.fr/index.php/lizmap/service'
CANADA_LOOSE = [-139, 47, -121, 56]
FRENCH_LOOSE = [2, 39, 11, 45]
DATE_CREATED = 'Date Created\n(Timestamp from Avenza Maps)'


def fetch(url, cap, params=None, statuses=(200,)):
    with requests.get(url, params=params, auth=lambda r: r, stream=True,
                      headers={'Accept-Encoding': 'identity'}, timeout=(8, 14)) as response:
        data = response.raw.read(cap + 1, decode_content=True)
        if len(data) > cap or response.status_code not in statuses:
            raise RuntimeError(f'Bounded public read failed: {response.status_code}, {len(data)} bytes')
        return data, {'status': response.status_code, 'url': response.url, 'bytes': len(data),
                      'sha256': sha256(data).hexdigest()}


def calendar_day(value):
    if '-' in value:
        return date.fromisoformat(value)
    return datetime.strptime(value, '%m/%d/%Y').date()


def add_position(row, extent):
    lon, lat = float(row['Longitude']), float(row['Latitude'])
    swapped = not (-180 <= lon <= 180 and -90 <= lat <= 90)
    if swapped:
        lon, lat = lat, lon
    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
        raise ValueError('Coordinates outside WGS84 extent in both orders')
    extent[0] = min(extent[0], lon)
    extent[1] = min(extent[1], lat)
    extent[2] = max(extent[2], lon)
    extent[3] = max(extent[3], lat)
    return swapped


def read_dfo(source):
    raw, file_read = fetch(DFO + 'overflight_observations_2021_2023_csv.zip', 1_550_000)
    guide, dictionary_read = fetch(DFO + 'Overflight%20Data_Dictionary_EN_new.csv', 5_000)
    glossary = list(csv.DictReader(guide.decode('utf-8-sig').splitlines()))
    clock_description, = [row['Description'] for row in glossary if 'Date Created' in row['Field Name']]
    if 'weeks after' not in clock_description:
        raise ValueError('Published dating semantics have changed')

    years = {}
    with ZipFile(BytesIO(raw)) as archive:
        for member in archive.infolist():
            if not member.filename.endswith('.csv'):
                continue
            if member.file_size > 4_000_000:
                raise ValueError('DFO member exceeds pilot cap')
            counts = Counter()
            extent = [180, 90, -180, -90]
            dates, flights = set(), set()
            delays = []
            with TextIOWrapper(archive.open(member), encoding='utf-8-sig', newline='') as reader:
                fields = csv.DictReader(reader)
                for row in fields:
                    counts['observation_rows'] += 1
                    try:
                        swapped = add_position(row, extent)
                        counts['position_present'] += 1
                        counts['coordinate_columns_reversed'] += swapped
                    except ValueError:
                        counts['position_missing'] += 1
                    numbers = [row[k] for k in ('1. Rec Boat Fishing', '2. Rec Boats Running')]
                    count = sum(int(value) for value in numbers if value.isdigit())
                    counts['reported_recreational_boats'] += count
                    counts['points_counting_multiple_boats'] += count > 1
                    try:
                        day = calendar_day(row['Date'])
                    except ValueError:
                        counts['flight_day_missing_or_unparseable'] += 1
                        continue
                    dates.add(day)
                    flights.add(row['Filename/FlightID'])
                    try:
                        created = datetime.fromisoformat(row[DATE_CREATED].replace('_', '-'))
                    except ValueError:
                        continue
                    counts['parseable_pin_datetime'] += 1
                    delay = (created.date() - day).days
                    delays.append(delay)
                    counts['pin_date_same_as_flight'] += delay == 0
                    counts['pin_date_after_flight'] += delay > 0
                    counts['pin_date_before_flight'] += delay < 0
            year, = set(day.year for day in dates)
            loose = box(*CANADA_LOOSE)
            extent_geom = box(*extent)
            years[year] = {
                'counts': dict(counts), 'flight_ids': len(flights), 'calendar_days': len(dates),
                'first_flight_day': min(dates).isoformat(), 'last_flight_day': max(dates).isoformat(),
                'pin_day_minus_flight_day_range': [min(delays), max(delays)], 'observation_bbox': extent,
                'bbox_inside_existing_wide_bc_query': loose.covers(extent_geom),
                'raw_nominal_bbox_intersections_same_year': sum(
                    parse(name)[1].startswith(str(year)) and geom.intersects(extent_geom)
                    for name, geom in source.items()),
            }
    return {'source': file_read, 'dictionary': dictionary_read, 'annual': years,
            'public_pin_field_designation': 'map pin placement, potentially weeks after actual flight',
            'public_confirmed_exposure_utc_field': False,
            'wide_bc_query_intersections': sum(geom.intersects(box(*CANADA_LOOSE)) for geom in source.values())}


def read_medobs(source):
    project = {'repository': 'observatoiresetsitesateliers', 'project': 'medobs'}
    raw, receipt = fetch(MEDOBS, 280_000, project | {'SERVICE':'WMS', 'VERSION':'1.3.0','REQUEST':'GetCapabilities'})
    denied, wfs = fetch(MEDOBS, 10_000, project | {'SERVICE':'WFS', 'VERSION':'1.0.0','REQUEST':'GetCapabilities'}, (200,403))
    root = ElementTree.fromstring(raw)
    failure = ElementTree.fromstring(denied).find('.//{*}ServiceException')
    if failure is not None:
        wfs['exception_code'] = failure.get('code')
    years = {}
    valid = []
    for layer in root.findall('.//{*}Layer'):
        name = layer.findtext('{*}Name') or ''
        name_match = re.fullmatch(r'(Activites|mouillages?)_(20[0-9]{2})', name)
        if name_match is None:
            continue
        geographic = layer.find('{*}EX_GeographicBoundingBox')
        coords = [float(geographic.findtext('{*}' + key)) for key in
                  ('westBoundLongitude','southBoundLatitude','eastBoundLongitude','northBoundLatitude')]
        w,s,e,n = coords
        is_geographic = -180 <= w < e <= 180 and -90 <= s < n <= 90
        product = {
            'name': name, 'reported_wgs84_bbox': coords, 'valid_wgs84_bbox': is_geographic,
            'time_dimension_count': len(layer.findall('.//{*}Dimension')),
        }
        if is_geographic:
            geom = box(*coords)
            if box(*FRENCH_LOOSE).covers(geom):
                valid.append(geom)
            product['same_year_rf_nominal_intersections'] = sum(
                parse(radar)[1].startswith(name_match[2]) and footprint.intersects(geom)
                for radar, footprint in source.items())
        years[name] = product
    widest = unary_union(valid)
    return {
        'wms': receipt, 'wfs': wfs, 'annual_point_or_mooring_layers': years,
        'intersection_with_in_region_annual_extent_union_any_year': sum(g.intersects(widest) for g in source.values()),
        'wide_reference_bbox': FRENCH_LOOSE,
        'wide_reference_bbox_intersections': [
            name for name, geom in source.items() if geom.intersects(box(*FRENCH_LOOSE))
        ],
    }


def verify(result):
    assert result['public_raw_mothers'] == 145
    dfo = result['dfo']
    assert dfo['source']['bytes'] == 1_481_079
    assert dfo['dictionary']['bytes'] == 2235
    assert dfo['wide_bc_query_intersections'] == 0
    assert not dfo['public_confirmed_exposure_utc_field']
    for y in dfo['annual'].values():
        c = y['counts']
        assert y['bbox_inside_existing_wide_bc_query']
        assert y['raw_nominal_bbox_intersections_same_year'] == 0
        assert c['points_counting_multiple_boats'] > 0
        assert c['parseable_pin_datetime'] == sum(c.get(k, 0) for k in ('pin_date_same_as_flight','pin_date_after_flight','pin_date_before_flight'))
    assert max(y['pin_day_minus_flight_day_range'][1] for y in dfo['annual'].values()) >= 30
    med = result['medobs']
    assert med['intersection_with_in_region_annual_extent_union_any_year'] == 0
    assert len(med['annual_point_or_mooring_layers']) >= 20
    assert all(s.get('same_year_rf_nominal_intersections', 0) == 0 for s in med['annual_point_or_mooring_layers'].values())
    assert result['new_formal_scoring_area_km2'] == 0


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--catalogue', type=Path)
    args = parser.parse_args()
    if args.catalogue is None:
        verify(json.loads(args.output.read_text(encoding='utf-8')))
        print('Verified public aerial census counts and overlap bounds')
        return
    source = registry(args.catalogue)
    with ThreadPoolExecutor(2) as pool:
        dfo, medobs = pool.submit(read_dfo, source), pool.submit(read_medobs, source)
        result = {'public_raw_mothers': len(source), 'dfo': dfo.result(), 'medobs': medobs.result(),
                  'new_formal_scoring_area_km2': 0}
    verify(result)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()



