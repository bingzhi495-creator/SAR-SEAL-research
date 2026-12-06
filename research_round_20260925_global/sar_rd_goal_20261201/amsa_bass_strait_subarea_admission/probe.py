"""Read public AMSA metadata and test overlap with the 5A44 IW archive record."""

import argparse
import io
import json
import math
from pathlib import Path
import re
from urllib.parse import parse_qs, urljoin, urlsplit
from xml.etree import ElementTree

from bs4 import BeautifulSoup
from pypdf import PdfReader
import requests
from shapely.geometry import box, shape


AMSA = 'https://www.operations.amsa.gov.au/spatial/DataServices'
CDSE = 'https://catalogue.dataspace.copernicus.eu/odata/v1/Products'
STAC = 'https://earth-search.aws.element84.com/v1/search'
AODN = 'https://data-uplift-public.s3.amazonaws.com/'
AIS_MONTH = '2025-10'
SCENE_ID = 'fcc3c2e9-3964-4603-88a1-0aae97274a54'
GRD_ID = 'S1A_IW_GRDH_1SDV_20251027T193332_20251027T193357_061615_07B26B'
METADATA_NAME = 'cts_sub_areas_monthly_dataset_10_2025_metadata.pdf'


def request(session, url, limit, **kwargs):
    with session.get(url, timeout=25, stream=True, allow_redirects=False, **kwargs) as response:
        data = response.raw.read(limit + 1, decode_content=True)
        if len(data) > limit:
            raise ValueError(f'Response exceeds the {limit}-byte limit')
        return response.status_code, response.headers, data


def require_200(session, url, limit, **kwargs):
    status, _, data = request(session, url, limit, **kwargs)
    if status != 200:
        raise ValueError(f'Expected HTTP 200, received {status}')
    return data


def read_metadata(session):
    index = require_200(session, f'{AMSA}/DigitalData', 1024 * 1024).decode('utf-8', 'replace')
    rows = re.findall(r'<strong>Vessel Traffic Data Sub-areas ([A-Za-z]+) 2025</strong>.*?openDownload\((\d+)\)', index, re.S)
    month_ids = {month: int(item_id) for month, item_id in rows}
    item_id = month_ids['October']
    if len(month_ids) != 12 or item_id != 6270:
        raise ValueError('Official 2025 catalogue changed')

    download = f'{AMSA}/Download?contentItemId={item_id}'
    entry = require_200(session, download, 16 * 1024)
    soup = BeautifulSoup(entry, 'html.parser')
    form = soup.find('form')
    terms_field = form.find('input', attrs={'type': 'checkbox', 'name': 'TermsAccepted'})
    link = soup.find('a', string=lambda label: label and METADATA_NAME in label)
    pdf = require_200(session, urljoin(download, link['href']), 256 * 1024)
    doc = PdfReader(io.BytesIO(pdf))
    extent = doc.pages[1].extract_text().split('Geographic Extent Bass Strait Area:', 1)[1].split('Geographic Extent', 1)[0]
    bounds = [float(re.search(rf'{name}\s*:\s*(-?\d+\.\d+)', extent)[1]) for name in ('Xmin', 'Ymin', 'Xmax', 'Ymax')]
    lineage = ' '.join(doc.pages[2].extract_text().split())
    cadence = int(re.search(r'minimum time interval between successive vessel position reports of (\d+) minutes', lineage)[1])
    count = int(re.search(r'([\d,]+) point features in the Bass Strait dataset', lineage)[1].replace(',', ''))
    fields = ' '.join(doc.pages[3].extract_text().split()).split('The table below', 1)[0]
    timestamp = re.search(r'TIMESTAMP Text Vessel position report UTC timestamp in (.+?) format', fields)[1]
    size = re.search(r'File size:\s*([\d.]+)MB', ' '.join(soup.stripped_strings))[1]
    receipt = {
        'index_bytes': len(index.encode('utf-8')),
        'subareas_2025_index_public_items': month_ids,
        'official_october_item': download,
        'item_html_bytes': len(entry),
        'archive_advertised_mb': float(size),
        'archive_form_http_method': form['method'].upper(),
        'archive_form_terms_checkbox': bool(terms_field),
        'archive_access_attempted': False,
        'archive_data_rows_actually_read': 0,
        'public_metadata_pdf_filename': METADATA_NAME,
        'pdf_bytes': len(pdf),
        'pdf_pages': len(doc.pages),
        'publisher_reported_bass_strait_bounds_lonlat': bounds,
        'publisher_reported_bass_strait_point_records': count,
        'publisher_reported_minimum_same_craft_gap_seconds': cadence * 60,
        'publisher_reported_timestamp_format_utc': timestamp,
        'publisher_reported_anonymous_craft_field': 'CRAFT_ID' in fields,
        'report_timestamp_format_empirically_verified_on_bass_rows': False,
    }
    receipt['short_window_same_craft_bracketing_nominally_possible'] = {
        str(radius): 2 * radius >= cadence * 60 for radius in (60, 120, 300, 900)
    }
    return receipt


def check_aodn(session):
    data = require_200(session, AODN, 16 * 1024, params={
        'list-type': 2,
        'prefix': 'stored/datauplift/amsa/dataset/year=2025/',
        'delimiter': '/',
        'max-keys': 40,
    })
    report = ElementTree.fromstring(data)
    sources = [entry.findtext('{*}Prefix').split('source=')[-1].rstrip('/') for entry in report.findall('{*}CommonPrefixes')]
    return {
        'list_bytes': len(data),
        'truncated': report.findtext('{*}IsTruncated') == 'true',
        'source_partitions': sources,
        'bass_strait_partitions': [name for name in sources if re.search('bass|strait|sub.area', name, re.I)],
        'observed_point_bytes_read': 0,
    }


def area_approx_km2(polygon):
    longitude_scale = math.cos(math.radians(polygon.centroid.y))
    return polygon.area * (6371.0088 * math.pi / 180)**2 * longitude_scale


def inspect_scene(session, bounds, known_catalogue, previous_raw):
    scope = box(*bounds)
    product = json.loads(require_200(session, f'{CDSE}({SCENE_ID})', 16 * 1024))
    nominal = shape(product['GeoFootprint'])
    overlap = nominal.intersection(scope)
    if overlap.is_empty:
        raise ValueError('Expected the official subarea bounds and nominal 5A44 scene to overlap')
    records = json.loads(known_catalogue.read_text(encoding='utf-8'))['queries']
    known = [parse_qs(urlsplit(record['receipt']['url']).query) for record in records]
    spatial_hits = sum(scope.intersects(box(*map(float, entry['bbox'][0].split(',')))) for entry in known)
    month_hits = sum(AIS_MONTH in entry['datetime'][0] for entry in known)
    current_receipt = json.loads(previous_raw.read_text(encoding='utf-8'))
    access_before = current_receipt['products'][product['Name']]['raw_access']
    return product, {
        'name': product['Name'],
        'scene_catalogue_utc': product['ContentDate'],
        'nominal_footprint_bounds_lonlat': [*nominal.bounds],
        'nominal_scene_approx_km2': round(area_approx_km2(nominal), 1),
        'intersection_approx_km2': round(area_approx_km2(overlap), 1),
        'intersection_fraction_approx': round(area_approx_km2(overlap) / area_approx_km2(nominal), 6),
        'intersection_includes_land_and_water': True,
        'area_basis': 'Degree-space polygon clipping, mean Earth radius and local centroid latitude scale',
        'raw_archive_probe_repeated': False,
        'previous_5a44_raw_access_receipt': access_before,
        'previous_anonymous_raw_roster_count': len(known),
        'previous_anonymous_raw_roster_spatial_bbox_hits': spatial_hits,
        'previous_anonymous_raw_roster_time_queries_in_2025_10': month_hits,
    }


def test_grd(session, raw_product):
    bbox = ','.join(str(x) for x in shape(raw_product['GeoFootprint']).bounds)
    response = json.loads(require_200(session, STAC, 48 * 1024, params={
        'collections': 'sentinel-1-grd',
        'bbox': bbox,
        'datetime': '2025-10-27T19:30:00Z/2025-10-27T19:36:00Z',
        'limit': 10,
    }))
    exact = [feature for feature in response['features'] if feature['id'] == GRD_ID]
    if len(exact) != 1:
        raise ValueError('Expected one matching focused GRD product')
    grd = exact[0]
    asset = urlsplit(grd['assets']['vh']['href'])
    if asset.scheme != 's3' or asset.netloc != 'sentinel-s1-l1c' or asset.query:
        raise ValueError('Unexpected public GRD bucket')
    url = f'https://{asset.netloc}.s3.eu-central-1.amazonaws.com{asset.path}'
    status, headers, data = request(session, url, 4096, headers={'Range': 'bytes=0-4095'})
    tiff_magic = data[:4] in (b'II*\x00', b'MM\x00*')
    return {
        'name': GRD_ID, 'asset': url,
        'overpass_overlap_nominal': shape(grd['geometry']).intersects(shape(raw_product['GeoFootprint'])),
        'same_orbit_datatake_name_tokens': '_061615_07B26B' in GRD_ID and '_061615_07B26B' in raw_product['Name'],
        'product_level': 'GRD focused image',
        'http': status, 'content_range': headers.get('Content-Range'),
        'received_bytes': len(data), 'has_tiff_magic': tiff_magic,
        'native_echo_bytes': 0,
    }


def main():
    base = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('receipt.json'))
    parser.add_argument('--anonymous-roster', type=Path, default=base / 'rfinject_full_optical_catalogue_join' / 'earth_search.json')
    parser.add_argument('--previous-raw-receipt', type=Path, default=base / 'aodn_amsa_australasia_iw_admission' / 'receipt.json')
    args = parser.parse_args()
    with requests.Session() as session:
        session.trust_env = False
        session.headers['Accept-Encoding'] = 'identity'
        metadata = read_metadata(session)
        aodn = check_aodn(session)
        raw, scope = inspect_scene(session, metadata['publisher_reported_bass_strait_bounds_lonlat'], args.anonymous_roster, args.previous_raw_receipt)
        grd = test_grd(session, raw)
    receipt = {'amsa': metadata, 'aodn': aodn, 'scene_scope': scope, 'grd_control': grd,
               'admitted_native_rd_scene_count': 0, 'admitted_area_km2': 0}
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
