"""Join bounded public MSSWD ZIP inventories to the established RFInject catalogue."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import runpy
from struct import Struct

import requests
from shapely.geometry import shape

HERE = Path(__file__).resolve().parent
ZENODO = 'https://zenodo.org/records/13870226/files/'
EARTH = 'https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/'
ARCHIVES = ((1, 2_146_271_866), (2, 2_965_459))
S2 = re.compile(r'S2[ABCD]_MSIL2A_(\d{8}T\d{6})_N\d{4}_R\d{3}_T\d{2}[A-Z]{3}_\d{8}T\d{6}')
ZIP_END = Struct('<4s4H2IH')
WINDOW_SECONDS = 180


def get(url, cap, *, offset=None, total=None):
    headers = {'Accept-Encoding': 'identity'}
    if offset is not None:
        end = offset + cap - 1
        headers['Range'] = f'bytes={offset}-{end}'
    with requests.get(url, headers=headers, auth=lambda request: request, stream=True,
                      timeout=(8, 18)) as response:
        expected_range = None if offset is None else f'bytes {offset}-{end}/{total}'
        expected_status = 200 if offset is None else 206
        actual_range = response.headers.get('Content-Range')
        if response.status_code != expected_status or actual_range != expected_range:
            raise ValueError(f'Unexpected HTTP {response.status_code} and range {actual_range} for {url}')
        data = response.raw.read(cap + 1, decode_content=True)
        if len(data) > cap or (offset is not None and len(data) != cap):
            raise ValueError(f'Unexpected body length for {url}')
        receipt = dict(url=url, status=response.status_code, bytes=len(data), content_range=actual_range,
                       etag=response.headers.get('ETag'), sha256=sha256(data).hexdigest())
    return data, receipt


def zip_inventory(spec):
    number, total = spec
    url = f'{ZENODO}CL012-20241001T142346Z-{number:03d}.zip'
    tail, tail_receipt = get(url, 65_557, offset=total - 65_557, total=total)
    marker = tail.rfind(b'PK\x05\x06')
    if marker < 0 or len(tail) - marker != ZIP_END.size:
        raise ValueError('Expected ordinary single-object ZIP end record')
    _, disk, cd_disk, current, members, length, start, comment = ZIP_END.unpack_from(tail, marker)
    if disk or cd_disk or comment or current != members or not 0 < length < 800_000:
        raise ValueError('Unexpected ZIP central-directory layout or size')
    if start + length != total - ZIP_END.size:
        raise ValueError('ZIP directory does not end at its expected absolute offset')
    directory, directory_receipt = get(url, length, offset=start, total=total)
    if tail_receipt['etag'] != directory_receipt['etag']:
        raise ValueError('Archive object changed during directory reads')
    position = 0
    names = []
    for _ in range(members):
        if directory[position:position + 4] != b'PK\x01\x02':
            raise ValueError('Expected a ZIP central-directory member')
        name_length, extras, comment = Struct('<3H').unpack_from(directory, position + 28)
        begin = position + 46
        names.append(directory[begin:begin + name_length].decode('utf-8'))
        position = begin + name_length + extras + comment
    if position != len(directory):
        raise ValueError('Central-directory member count and byte size disagree')
    return names, dict(total_archive_bytes=total, members=members,
                       directory_reads=[tail_receipt, directory_receipt])


def clock(text):
    return datetime.strptime(text, '%Y%m%dT%H%M%S')


def distance(point, begin, end):
    return max(0, (begin - point).total_seconds(), (point - end).total_seconds())


def check_geometry(task):
    product, raw_parent, optical_time, begin, end, raw_geometry = task
    platform, _, sensed, _, _, tile, _ = product.split('_')
    item_id = f'{platform}_{tile[1:]}_{sensed[:8]}_0_L2A'
    metadata, receipt = get(EARTH + item_id, 96_000)
    feature = json.loads(metadata)
    properties = feature['properties']
    if feature['id'] != item_id or properties['s2:product_uri'] != product + '.SAFE':
        raise ValueError('Source and public STAC product names disagree')
    tile_time = datetime.fromisoformat(properties['datetime'].replace('Z', '+00:00')).replace(tzinfo=None)
    return dict(optical_product=product, raw_parent=raw_parent, tile_datetime_utc=properties['datetime'],
                product_name_gap_seconds=distance(optical_time, begin, end),
                tile_datetime_gap_seconds=distance(tile_time, begin, end),
                positive_nominal_footprint_overlap=shape(feature['geometry']).intersection(raw_geometry).area > 0,
                receipt=receipt)


def run(cache):
    helper = runpy.run_path(str(HERE.parent/'sarfish_holdout_honduras_reference'/'probe.py'))
    radar = {}
    for name, geometry in helper['registry'](cache).items():
        _, start, stop = helper['parse'](name)
        radar[name] = (clock(start), clock(stop), geometry)
    with ThreadPoolExecutor(2) as pool:
        inventories = list(pool.map(zip_inventory, ARCHIVES))
    names = [name for items, _ in inventories for name in items]
    if len(names) != len(set(names)):
        raise ValueError('Archive members are not unique')
    png = [name for name in names if name.endswith('.png')]
    sources = Counter()
    for name in png:
        match = S2.search(name)
        if match is None:
            raise ValueError('Optical image member lacks a complete Sentinel-2 source name')
        sources[match[0]] += 1
    times = {product: clock(S2.fullmatch(product)[1]) for product in sources}
    gaps = [distance(time, begin, end) for time in times.values() for begin, end, _ in radar.values()]
    tasks = [(product, parent, time, begin, end, geometry)
             for product, time in sorted(times.items()) for parent, (begin, end, geometry) in radar.items()
             if time.date() in (begin.date(), end.date())]
    with ThreadPoolExecutor(3) as pool:
        inspected = list(pool.map(check_geometry, tasks))
    normalized_chips = {name.name for source in png if (name := PurePosixPath(source)).suffix == '.png'}
    return dict(release='https://zenodo.org/records/13870226', raw_parent_count=len(radar),
                archive_receipts=[receipt for _, receipt in inventories],
                archive_metadata_actual_bytes=sum(x['bytes'] for _, receipt in inventories
                                                  for x in receipt['directory_reads']),
                member_types=dict(sorted(Counter(PurePosixPath(name).suffix for name in names).items())),
                image_members_with_exact_product=len(png), distinct_png_basenames=len(normalized_chips),
                recovered_product_names=len(times),
                distinct_product_name_sensing_times=len(set(times.values())),
                earliest_product_name_time=min(times.values()).isoformat() + 'Z',
                latest_product_name_time=max(times.values()).isoformat() + 'Z',
                product_names_sha256=sha256('\n'.join(sorted(sources)).encode()).hexdigest(),
                compared_name_clock_pairs=len(gaps), name_clock_pairs_within_180_s=sum(x <= WINDOW_SECONDS for x in gaps),
                shortest_name_clock_gap_seconds=min(gaps), same_day_pair_count=len(inspected),
                same_day_geometry_checks=inspected,
                same_day_tile_metadata_actual_bytes=sum(x['receipt']['bytes'] for x in inspected),
                same_day_positive_nominal_footprint_overlaps=sum(x['positive_nominal_footprint_overlap'] for x in inspected),
                annotation_payload_entries_read=0, source_optical_pixels_read=0, new_radar_science_bytes_read=0,
                new_independently_confirmed_ship_instances=0, new_formal_scored_water_km2=0)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('ordinary_radar_catalogue_cache', type=Path)
    parser.add_argument('receipt', type=Path)
    args = parser.parse_args()
    args.receipt.write_text(json.dumps(run(args.ordinary_radar_catalogue_cache), indent=2, allow_nan=False) + '\n',
                            encoding='utf-8')
