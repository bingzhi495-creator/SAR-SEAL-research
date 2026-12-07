"""Reproduce the historically dated Hovden aid and wind turbine footprint join."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
import json
import re
import subprocess

import requests
from shapely.geometry import Point, Polygon

HERE = Path(__file__).resolve().parent
EFS = 'https://www.kartverket.no/efs-documents/editions/'
NOTICES = {'plan_2015': ('2015/efs17-2015.pdf', 40, 1_200_000),
           'established_2016': ('2016/Efs18-2016.pdf', 23, 1_350_000),
           'sector_changes_2020': ('2020/Efs01-2020.pdf', 44, 2_400_000)}
BURST = 'https://cmr.earthdata.nasa.gov/search/concepts/G3053869139-ASF.umm_json'
NVE = 'https://kart.nve.no/enterprise/rest/services/Vindkraft2/MapServer/'
STATION = (14 + 23 / 60, 68 + 54 / 60)
EARTH_RADIUS_M = 6_371_008.8


def distance_m(a, b):
    lon_a, lat_a = map(radians, a)
    lon_b, lat_b = map(radians, b)
    h = sin((lat_b - lat_a) / 2) ** 2 + cos(lat_a) * cos(lat_b) * sin((lon_b - lon_a) / 2) ** 2
    return 2 * EARTH_RADIUS_M * asin(sqrt(h))


def read(url, cap, params=None):
    with requests.get(url, params=params, stream=True, timeout=(8, 20),
                      headers={'Accept-Encoding': 'identity'}) as response:
        response.raise_for_status()
        content = response.raw.read(cap + 1, decode_content=True)
        assert len(content) <= cap
        return content, {'url': response.url, 'status': response.status_code, 'bytes': len(content),
                         'sha256': sha256(content).hexdigest()}


def notice(config):
    rel, page, cap = config
    body, receipt = read(EFS + rel, cap)
    assert body.startswith(b'%PDF') and body.rstrip().endswith(b'%%EOF')
    result = subprocess.run(['pdftotext', '-f', str(page), '-l', str(page), '-layout', '-', '-'],
                            input=body, check=True, capture_output=True)
    return result.stdout.decode('utf8'), receipt | {'page': page}


def coord_groups(text):
    m = re.search(r"68°\s+([\d.]+)'\s*N,?.*?14°\s+([\d.]+)'\s*E", text, re.S)
    assert m is not None
    lat, lon = map(float, m.groups())
    return (14 + lon / 60, 68 + lat / 60)


def around(text, key, above, below):
    lines = text.splitlines()
    index = next(i for i, line in enumerate(lines) if key in line)
    return '\n'.join(lines[index - above:index + below])


def evidence(notices, polygon):
    planned = around(notices['plan_2015'][0], '805100', 1, 4)
    established = around(notices['established_2016'][0], 'Insert new Hovden light', 2, 3)
    altered = around(notices['sector_changes_2020'][0], '805100', 0, 4)
    assert 'Lykt etablert' in notices['established_2016'][0]
    assert 'WGS84' in established and 'Sector alterations' in altered
    q = {key: coord_groups(text) for key, text in [('plan_2015', planned), ('established_2016', established),
                                                   ('sector_changes_2020', altered)]}
    anchor = q['established_2016']
    sources = {year: receipt | {'wgs84_lon_lat': list(q[year]), 'inside_vh_catalogue_footprint': polygon.covers(Point(q[year]))}
               for year, (_, receipt) in notices.items()}
    assert q['sector_changes_2020'] == anchor and all(row['inside_vh_catalogue_footprint'] for row in sources.values())
    return {'light_no': '805100', 'type': 'Fixed outer-breakwater aid to navigation', 'sources': sources,
            'reference_use_lon_lat': list(anchor),
            'plan_vs_published_established_point_m': distance_m(q['plan_2015'], anchor),
            'distance_hydrophone_reference_to_fixed_aid_m': distance_m(STATION, anchor)}


def turbines(polygon):
    where = {'f': 'json', 'where': 'anleggsnr=10194', 'outSR': '4326'}
    plant_body, plant_receipt = read(NVE + '0/query', 50_000, where | {'outFields': 'anleggsnr,forsteidriftdato,antallturbiner,status'})
    turbine_body, turbine_receipt = read(NVE + '4/query', 60_000, where | {'outFields': 'anleggsnr,datafangstdato,noyaktighet,status'})
    plant_db, turbines_db = json.loads(plant_body), json.loads(turbine_body)
    assert not plant_db.get('exceededTransferLimit') and not turbines_db.get('exceededTransferLimit')
    plant, = plant_db['features']
    installed = datetime.fromtimestamp(plant['attributes']['forsteidriftdato'] / 1000, timezone.utc)
    assert installed.date().isoformat() == '2018-10-15'
    rows = turbines_db['features']
    assert len(rows) == plant['attributes']['antallturbiner'] == 14
    within = sum(polygon.covers(Point(item['geometry']['x'], item['geometry']['y'])) for item in rows)
    source_dates = sorted({datetime.fromtimestamp(item['attributes']['datafangstdato'] / 1000,
                                                  timezone.utc).date().isoformat() for item in rows})
    return {'asset_id': 10194, 'plant': plant_receipt, 'turbines': turbine_receipt,
            'plant_first_operation_utc_date': installed.date().isoformat(),
            'current_geometries_metadata_dates_utc': source_dates,
            'turbine_count': len(rows), 'turbines_in_nominal_vh_polygon': within,
            'shore_status': 'onshore'}


def main():
    with ThreadPoolExecutor(max_workers=4) as pool:
        burst_job = pool.submit(read, BURST, 80000)
        jobs = {key: pool.submit(notice, config) for key, config in NOTICES.items()}
        body, burst_receipt = burst_job.result()
        item = json.loads(body)
        p, = item['SpatialExtent']['HorizontalSpatialDomain']['Geometry']['GPolygons']
        polygon = Polygon([(v['Longitude'], v['Latitude']) for v in p['Boundary']['Points']])
        assert polygon.is_valid and polygon.covers(Point(STATION))
        wind_job = pool.submit(turbines, polygon)
        clock = item['TemporalExtent']['RangeDateTime']
        sources = {key: future.result() for key, future in jobs.items()}
        return {'navigation_aid': evidence(sources, polygon), 'shore_wind_farm': wind_job.result(),
                'burst_catalogue': burst_receipt, 'burst_utc': clock, 'paired_new_science_bytes': 0,
                'confirmed_ship_count': 0, 'formal_scored_area_km2': 0,
                'radar_peak_independently_attributed': False}


if __name__ == '__main__':
    (HERE / 'receipt.json').write_text(json.dumps(main(), sort_keys=True, indent=2) + '\n', encoding='utf8')
