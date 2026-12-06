"""Compare official original radar catalogues with readable harbor reference archives."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
from urllib.parse import quote, urlencode, urlsplit
import json
import runpy
import subprocess
import zipfile

from shapely.geometry import Polygon, box

from stream import ANCHORS, CMR, RemoteZip, fetch

HERE = Path(__file__).resolve().parent
COLLECTION = 'C1214470561-ASF'
PORTS = {
    'brest': ('2016-03-01', '2016-03-24', (-4.58, 48.25, -4.30, 48.44)),
    'piraeus': ('2019-12-01', '2019-12-25', (23.47, 37.84, 23.67, 38.00)),
    'rotterdam': ('2021-01-01', '2021-01-15', (3.75, 51.81, 4.51, 52.12)),
}
SENSOR_FRAMES = {
    'brest': ('20151001', '20160331', (-7.8, 46, -3, 50)),
    'piraeus': ('20170509', '20191226', (22.0, 36.9, 25.0, 38.5)),
    'vessel_ai': ('20210101', '20210131', (2.53, 51.50, 17.50, 60.50)),
}
CEREMA_BASE = 'https://www.data.gouv.fr/api/1/datasets/trafic-maritime-en-france-metropolitaine-positions-ais-'
ASF_ZIP = 'https://sentinel1.asf.alaska.edu/RAW/SA/'
BREST_ZIP = 'https://zenodo.org/records/1167595/files/' + quote('[P1] AIS Data.zip')
VESSEL_AI = 'https://zenodo.org/records/7102043/files/'
CDSE = 'https://catalogue.dataspace.copernicus.eu/odata/v1/Products'
CDSE_DOWNLOAD = 'https://download.dataspace.copernicus.eu/odata/v1/Products'


def official(case):
    name, (start, stop, bounds) = case
    url = f'{CMR}?'+urlencode(dict(collection_concept_id=COLLECTION,
                                  temporal=f'{start}T00:00:00Z,{stop}T23:59:59Z',
                                  bounding_box=','.join(map(str, bounds)), page_size=35, sort_key='start_date'))
    body, code, _ = fetch(url, 300_000)
    assert code == 200
    package = json.loads(body)['feed']['entry']
    assert len(package) < 35
    selected = []
    for entry in package:
        if '_IW_' not in entry.get('producer_granule_id', ''):
            continue
        points = [float(x) for x in entry['polygons'][0][0].split()]
        footprint = Polygon(list(zip(points[1::2], points[::2])))
        if not footprint.intersects(box(*bounds)):
            continue
        selected.append({'id': entry['id'], 'product': entry['producer_granule_id'],
                         'start_utc': entry['time_start'], 'stop_utc': entry['time_end']})
    acquisitions = {v['product'].split('_')[-2] for v in selected}
    return name, dict(url=url, bytes=len(body), sha256=sha256(body).hexdigest(), all_returned=len(package),
                      distinct_iw_acquisitions=len(acquisitions), iw_slices=selected)


def range_receipt(url):
    options = ['curl.exe', '-sS', '--max-time', '15', '--max-filesize', '4096', '--range', '0-31',
               '--write-out', '\n%{http_code}|%{redirect_url}|%header{content-range}', url]
    result = subprocess.run(options, capture_output=True, check=True)
    body, summary = result.stdout.rsplit(b'\n', 1)
    code, redirect, range_info = summary.split(b'|', 2)
    content_is_archive = body[:4] == b'PK\x03\x04' or body[:6] == b"7z\xbc\xaf'\x1c"
    return dict(url=url, status=int(code), received_bytes=len(body), archive_header=content_is_archive,
                scientific_bytes=len(body) if int(code) == 206 and content_is_archive else 0,
                returned_range=range_info.decode(), redirect_host=urlsplit(redirect.decode()).netloc or None)


def ofb(year):
    url = f'{CEREMA_BASE}{year}-1/'
    body, code, _ = fetch(url, 65_000)
    result = json.loads(body)
    text = ' '.join(result.get('extras', {}).get('dcat', {}).get('provenance', [])).lower()
    return str(year), dict(http=code, url=url, bytes=len(body), sha256=sha256(body).hexdigest(),
                           data_resources=len(result['resources']), catalogue_archived=bool(result['archived']),
                           utc_dynamic_field_documented=all(x in text for x in ('datetime', 'utc', 'lon', 'lat', 'mmsi')),
                           local_day_partition_documented='europe-paris' in text)


def cdse_range(scene):
    product = scene['product']
    query = CDSE+'?'+urlencode({'$filter': f"Collection/Name eq 'SENTINEL-1' and startswith(Name,'{product}')",
                               '$select': 'Id,Name,ContentLength,Online'})
    body, code, _ = fetch(query, 65_000)
    assert code == 200
    item, = json.loads(body)['value']
    assert item['Name'] == product + '.SAFE'
    access = range_receipt(f"{CDSE_DOWNLOAD}({item['Id']})/$value")
    return dict(product=product, catalogue_url=query, catalogue_bytes=len(body),
                catalogue_sha256=sha256(body).hexdigest(), online=item['Online'], declared_bytes=item['ContentLength'],
                anonymous_archive_access=access)


def run(cache):
    registry = runpy.run_path(str(HERE.parent / 'sarfish_holdout_honduras_reference/probe.py'))
    parents = registry['registry'](cache)
    scope_counts = {}
    for key, (start, stop, bounds) in SENSOR_FRAMES.items():
        identifiers = [product for product in parents if start <= registry['parse'](product)[1][:8] <= stop]
        scope_counts[key] = dict(in_time=len(identifiers),
                                 nominal_spatial_intersections=sum(box(*bounds).intersects(parents[p]) for p in identifiers))
    with ThreadPoolExecutor(4) as pool:
        entries = dict(pool.map(official, PORTS.items()))
        ofb_years = dict(pool.map(ofb, [2021, 2022, 2023, 2024]))
        scenes = {'brest': (0, 1), 'piraeus': (0, 2), 'rotterdam': (2,)}
        paths = [ASF_ZIP+entries[name]['iw_slices'][i]['product']+'.zip' for name, ints in scenes.items() for i in ints]
        raw = list(pool.map(range_receipt, paths))
        vessel_ai = list(pool.map(range_receipt, (f'{VESSEL_AI}ais2021_part{i}.7z' for i in (1, 2))))
        anchors = [scene for scene in entries['piraeus']['iw_slices'] if scene['id'] in ANCHORS]
        assert {scene['id'] for scene in anchors} == set(ANCHORS)
        cdse = list(pool.map(cdse_range, anchors))
    archive = RemoteZip(BREST_ZIP)
    with zipfile.ZipFile(archive) as data:
        members = {entry.filename: entry.compress_size for entry in data.infolist()}
    return dict(official_asf_catalogue=entries, asf_anonymous_probe=raw, cdse_anonymous_probe=cdse, ofb_cerema=ofb_years,
                ordinary_rf_inject_parents=len(parents), ordinary_rf_inject_reference_screen=scope_counts,
                public_ais_receipts={'brest_zip': dict(url=BREST_ZIP, request_count=archive.requests,
                                                      bytes=archive.received, source_size=archive.size,
                                                      sha256=archive.digest.hexdigest(), members=members),
                                     'vessel_ai': vessel_ai},
                assessed_formal_scored_area_km2=0, historical_reference_identity_scored=False)


if __name__ == '__main__':
    argument = ArgumentParser(description=__doc__)
    argument.add_argument('cache', type=Path)
    args = argument.parse_args()
    (HERE / 'catalogue.json').write_text(json.dumps(run(args.cache), indent=2, sort_keys=True) + '\n', encoding='utf8')
