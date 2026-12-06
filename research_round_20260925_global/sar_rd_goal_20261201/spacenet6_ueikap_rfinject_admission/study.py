"""Audit public SpaceNet-6 and UEIKAP optical metadata against RFInject."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import runpy
import struct
import xml.etree.ElementTree as ET

from pyproj import Transformer
import requests
from shapely.geometry import box, shape
from shapely.ops import transform, unary_union
import tifffile


HERE = Path(__file__).resolve().parent
SN = 'https://spacenet-dataset.s3.amazonaws.com/'
SN_PREFIX = 'AOIs/AOI_11_Rotterdam/'
RGB = SN + SN_PREFIX + 'PS-RGB/SN6_AOI_11_Rotterdam_PS-RGB_TrainVal.tif'
EXTENT = SN + SN_PREFIX + 'extents_masks/SN6_AOI_11_Rotterdam_TrainVal-Extent.geojson'
ZO = 'https://zenodo.org/api/records/18391027/files/'
OPT_ZIP = ZO + 'UEIKAP_optical.zip/content'
ZIP_BYTES = 11_963_466_612
CDSE = 'https://catalogue.dataspace.copernicus.eu/odata/v1/Products'
S2 = re.compile(r'S2[ABCD]_MSIL2A_(\d{8}T\d{6})_N\d{4}_R\d{3}_T\d{2}[A-Z]{3}_\d{8}T\d{6}')
WINDOW = timedelta(seconds=180)


def fetch(url, cap, *, params=None, start=None, total=None):
    etag = None
    headers = {'Accept-Encoding': 'identity'}
    if start is not None:
        end = start + cap - 1
        headers['Range'] = f'bytes={start}-{end}'
    with requests.Session() as session:
        session.auth = lambda record: record
        with session.get(url, params=params, headers=headers, stream=True, timeout=(7, 14)) as response:
            response.raise_for_status()
            etag = response.headers.get('ETag')
            actual_range = response.headers.get('Content-Range')
            if start is not None and (response.status_code != 206 or actual_range != f'bytes {start}-{end}/{total}'):
                raise ValueError(f'Unexpected range result for {url}')
            data = response.raw.read(cap + 1, decode_content=True)
            if len(data) > cap or (start is not None and len(data) != cap):
                raise ValueError(f'Unexpected body length for {url}')
            return data, {'url': url, 'status': response.status_code, 'etag': etag,
                          'bytes': len(data), 'content_range': actual_range, 'sha256': sha256(data).hexdigest()}


def spacenet(parents):
    layer = 'geojson_buildings/'
    meta, directory = fetch(SN, 16 << 10, params={'list-type': 2, 'prefix': SN_PREFIX + layer, 'max-keys': 100})
    tree = ET.fromstring(meta)
    buildings = [item.text for item in tree.findall('{*}Contents/{*}Key')]
    if tree.findtext('{*}IsTruncated') != 'false' or not buildings or any('Buildings_' not in i for i in buildings):
        raise ValueError('Unexpected official SpaceNet label directory')
    g, geometry_receipt = fetch(EXTENT, 8 << 10)
    official = json.loads(g)
    coverage = unary_union([shape(x['geometry']) for x in official['features']])
    extent_crs = int(official['crs']['properties']['name'].split(':')[-1])
    head, image_receipt = fetch(RGB, 256 << 10, start=0, total=1_108_346_990)
    with tifffile.TiffFile(BytesIO(head)) as tiff:
        page = tiff.pages[0]
        tags = page.geotiff_tags
        tie = tags['ModelTiepoint']
        rx, ry = tags['ModelPixelScale'][:2]
        c, r, _, x, y, _ = tie
        height, width, _ = page.shape
        epsg = int(tags['ProjectedCSTypeGeoKey'])
        processing_tag = page.tags['DateTime'].value
    to_ll = Transformer.from_crs(epsg, 4326, always_xy=True).transform
    if extent_crs != epsg:
        raise ValueError('SpaceNet TIFF and released extent have different CRS')
    projected = box(x - c*rx, y + r*ry - height*ry, x - c*rx + width*rx, y + r*ry)
    measured_extent = coverage.intersection(projected)
    if measured_extent.is_empty or not 0.8 < measured_extent.area/projected.area <= 1:
        raise ValueError('Released AOI and GeoTIFF bounds unexpectedly disagree')
    physical = transform(to_ll, measured_extent.segmentize(250))
    a = datetime(2019, 8, 31, tzinfo=timezone.utc)
    b = a + timedelta(days=1) - timedelta(microseconds=1)
    spatial = [x for x in parents if x[2].intersection(physical).area > 0]
    day = [x for x in parents if x[0].date() == a.date()]
    time = [x for x in parents if (x[0]-WINDOW) <= b and (x[1]+WINDOW) >= a]
    return {'worldview_catalog_id': '1030050092F8EC00', 'published_capture_day_utc_envelope': a.date().isoformat(),
            'geotiff_DateTime_not_capture': processing_tag, 'spatial_pairs': len(spatial),
            'same_day_pairs': len(day), 'all_day_plus_180s_pairs': len(time),
            'joint_even_under_all_day_time_bound': sum(x[2].intersection(physical).area > 0 for x in time),
            'geotiff_epsg': epsg, 'grid_spacing_m': [rx, ry], 'raster_grid_shape': [height, width],
            'image_rectangle_km2': projected.area/1e6, 'release_extent_intersect_image_km2':
                measured_extent.area/1e6,
            'building_label_objects_in_directory': len(buildings), 'whole_scene_vessel_label_products': 0,
            'range_and_label_metadata_reads': [image_receipt, geometry_receipt, directory]}


def listing():
    readme, readme_receipt = fetch(ZO + 'README_UEIKAP.md/content', 8 << 10)
    if b'optical subset is intentionally empty' not in readme and b'empty in this version' not in readme:
        raise ValueError('Unexpected optical release notes')
    tail, tail_receipt = fetch(OPT_ZIP, 65_557, start=ZIP_BYTES-65_557, total=ZIP_BYTES)
    marker = tail.rfind(b'PK\x05\x06')
    locator = tail.rfind(b'PK\x06\x07')
    record = tail.rfind(b'PK\x06\x06')
    if not (0 <= record < locator < marker and len(tail)-marker == 22):
        raise ValueError('Unknown ZIP end markers')
    fields = struct.unpack_from('<4sQ2H2I4Q', tail, record)
    _, _, _, _, disk, cd_disk, n_this, n_all, length, beginning = fields
    if disk or cd_disk or n_this != n_all or length > (2 << 20) or beginning + length != ZIP_BYTES-len(tail)+record:
        raise ValueError('ZIP64 central directory exceeds registered single-object scope')
    cd, cd_receipt = fetch(OPT_ZIP, length, start=beginning, total=ZIP_BYTES)
    if cd_receipt['etag'] != tail_receipt['etag']:
        raise ValueError('ZIP object changed between exact ranges')
    counts = Counter()
    products = {'label_tiles': set(), 'image_tiles': set()}
    unknown = Counter()
    i = 0
    for _ in range(n_all):
        if cd[i:i+4] != b'PK\x01\x02':
            raise ValueError('Missing ZIP central header')
        names, extra, comment = struct.unpack_from('<3H', cd, i+28)
        item = cd[i+46:i+46+names].decode('utf-8')
        i += 46 + names + extra + comment
        if item.endswith('/'):
            counts['directory'] += 1
            continue
        parts = item.split('/')
        suffix = Path(item).suffix.lower()
        counts[f'{parts[1]}:{suffix}'] += 1
        role = {('labels','.txt'): 'label_tiles', ('images','.png'): 'image_tiles'}.get((parts[1], suffix))
        if role:
            m = S2.search(parts[-1])
            if m:
                products[role].add(m[0])
            else:
                unknown[role] += 1
    if i != len(cd):
        raise ValueError('Central-directory size and file count disagree')
    return products, {'listed_members': n_all, 'member_counts': dict(counts),
                      'members_without_exact_product_by_role': dict(unknown),
                      'unique_image_and_label_product_keys': len(products['label_tiles'] & products['image_tiles']),
                      'whole_scene_vessel_label_products': 0, 'public_optical_geotiff_members': 0,
                      'metadata_reads': [readme_receipt, tail_receipt, cd_receipt]}


def archive_row(product):
    fixed = {'$select': 'Name,ContentDate,GeoFootprint', '$top': 20}
    archive, receipt = fetch(CDSE, 96 << 10, params={**fixed, '$filter': f"Name eq '{product}.SAFE'"})
    docs = json.loads(archive)['value']
    attempts = [receipt]
    if not docs:
        spacecraft, _, sensing, _, _, tile, _ = product.split('_')
        for version in (0, 1):
            item_id = f'{spacecraft}_{tile[1:]}_{sensing[:8]}_{version}_L2A'
            url = f'https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/{item_id}'
            try:
                item_raw, item_receipt = fetch(url, 96 << 10)
            except requests.HTTPError as error:
                attempts.append({'url': url, 'status': error.response.status_code})
                continue
            except requests.RequestException as error:
                attempts.append({'url': url, 'error_type': type(error).__name__})
                continue
            item = json.loads(item_raw)
            attempts.append(item_receipt)
            props = item['properties']
            provider_product = props.get('s2:product_uri') or props.get('s2:product_name') or ''
            same_product = (provider_product.startswith('_'.join(product.split('_')[:3]) + '_')
                            and f'_{tile}_' in provider_product)
            if same_product:
                sensed = timestamp(sensing).isoformat()
                docs.append({'Name': provider_product, 'ContentDate': {'Start': sensed, 'End': sensed},
                             'GeoFootprint': item['geometry'], 'tile_datetime': props['datetime'], 'metadata_source': 'Earth Search'})
    return docs, attempts


def timestamp(text):
    return datetime.strptime(text, '%Y%m%dT%H%M%S').replace(tzinfo=timezone.utc)


def time_interval_distance(a, b, c, d):
    return max((a-d).total_seconds(), (c-b).total_seconds(), 0)


def ship_wakes(parents):
    products, report = listing()
    supported = products['label_tiles']
    elapsed = [(item, timestamp(S2.fullmatch(item)[1])) for item in sorted(supported)]
    days = {a.date() for a, _, _ in parents}
    same_day = [(p, t) for p, t in elapsed if t.date() in days]
    with ThreadPoolExecutor(max_workers=5) as pool:
        probes = list(pool.map(archive_row, [p for p, _ in same_day]))
    rows = []
    for (product, t), (docs, receipts) in zip(same_day, probes, strict=True):
        radars = [(a,b,g) for a,b,g in parents if t.date() in (a.date(), b.date())]
        geometries = [shape(x['GeoFootprint']) for x in docs]
        clocks = [(datetime.fromisoformat(x['ContentDate']['Start'].replace('Z', '+00:00')),
                   datetime.fromisoformat(x['ContentDate']['End'].replace('Z', '+00:00'))) for x in docs]
        if any(abs((c-t).total_seconds()) > 1.0 for c, _ in clocks):
            raise ValueError('Catalogue UTC disagrees with exact product sensing token')
        valid = [time_interval_distance(a,b,c,d) <= WINDOW.total_seconds() and geom.intersection(g).area > 0
                 for geom, (c,d) in zip(geometries, clocks, strict=True) for a,b,g in radars]
        rows.append({'optical_product': product, 'catalogue_rows': len(docs), 'exact_name_returned':
                     any(doc['Name'] == product + '.SAFE' and 'metadata_source' not in doc for doc in docs),
                     'same_day_parent_pairs': len(radars),
                     'published_tile_metadata_utc': sorted({doc['tile_datetime'] for doc in docs if 'tile_datetime' in doc}),
                     'same_day_spatial_intersection': any(geom.intersection(g).area > 0
                                                          for a,b,g in radars for geom in geometries) if geometries else None,
                     'joint_same_day_after_exact_UTC_and_geometry': any(valid) if geometries else None,
                     'minimum_filename_sensing_gap_s_for_day': min(time_interval_distance(a,b,t,t) for a,b,_ in radars),
                     'receipt': receipts})
    all_gaps = [time_interval_distance(a,b,t,t) for _,t in elapsed for a,b,_ in parents]
    report.update(labelled_optical_parent_products=len(elapsed), unique_sensing_timestamps=len({t for _,t in elapsed}),
                  image_parent_products=len(products['image_tiles']),
                  first_label_sensing_utc=min(t for _,t in elapsed).isoformat(),
                  last_label_sensing_utc=max(t for _,t in elapsed).isoformat(),
                  tested_cartesian_temporal_pairs=len(all_gaps),
                  product_name_temporal_pairs_within_180s=sum(g <= 180 for g in all_gaps),
                  globally_smallest_filename_sensing_gap_s=min(all_gaps),
                  same_day_catalogue_rows=rows)
    return report


def run(cache):
    helper = runpy.run_path(str(HERE.parent/'sarfish_holdout_honduras_reference'/'probe.py'))
    data = helper['registry'](cache)
    parents = [(*[helper['utc'](x) for x in helper['parse'](name)[1:]], footprint)
               for name, footprint in data.items()]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(f, parents) for f in (spacenet, ship_wakes)]
        sn, us = [item.result() for item in results]
    return {'RFInject_verified_parent_products': len(parents), 'spacenet6': sn, 'ueikap_optical': us,
            'formal_scored_km2': 0, 'source_optical_pixels_read': 0,
            'individual_track_data_read': 0, 'radar_echo_bytes_read': 0,
            'protocol_sha256': sha256((HERE/'PROTOCOL_ZH.md').read_bytes()).hexdigest()}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('ordinary_cmr_cache', type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.ordinary_cmr_cache), indent=2, allow_nan=False))
