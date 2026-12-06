from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import StringIO
import json
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
import re
import runpy
from urllib.parse import quote

import numpy as np
import requests
from shapely.geometry import Point
from shapely.ops import nearest_points
import zstandard


RF = ('https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/'
      's1a-iw-raw-s-hh-20240116t204634-20240116t204707-052137-064d52.zarr')
MARINE = 'https://erddap.marine.ie/erddap/tabledap/imipublicunderway.csv?'
ODEN = ('https://api.researchdata.se/dataset/2024-645/1/file/documentation/'
        'Shiptrack%20GEOEO%202024.geojson')
ODEN_SIZE = 8_117_951
ODEN_WIDTH = 16 * 1024
NAV = ('F263', 'D3C7', '1360', '4BEE')
ODEN_PASSES = ('FFF6', '3AED', 'AD36')
COMMON = Path(__file__).resolve().parents[1] / 'sarfish_holdout_honduras_reference/probe.py'
ODEN_RE = re.compile(rb'"coordinates":\s*\[([^\]]+)\]},\s*"properties":\s*\{"timestamp":\s*"([^"]+)"')


def fetch(url, cap, interval=None):
    headers = {'Accept-Encoding': 'identity'}
    if interval:
        low, high, size = interval
        headers['Range'] = f'bytes={low}-{high}'
    with requests.get(url, stream=True, auth=lambda req: req, headers=headers,
                      timeout=(6, 13)) as response:
        status = response.status_code
        content_range = response.headers.get('Content-Range')
        if interval and (status != 206 or content_range != f'bytes {low}-{high}/{size}'):
            raise ValueError(f'Unexpected public byte range for {url}')
        body = response.raw.read(cap + 1, decode_content=True)
    if len(body) > cap or (interval and len(body) != high - low + 1):
        raise ValueError(f'Unexpected response size for {url}')
    return body, {'url': url, 'http_status': status, 'bytes': len(body),
                  'sha256': sha256(body).hexdigest(), 'content_range': content_range}


def distance_km(point, area):
    x, y = nearest_points(point, area)[1].coords[0]
    ds = sin(radians(y - point.y) / 2) ** 2
    dl = cos(radians(point.y)) * cos(radians(y)) * sin(radians(x - point.x) / 2) ** 2
    return round(6371.0088 * 2 * asin(sqrt(ds + dl)), 3)


def check_coords(records, start, stop, area):
    def summarize(rows):
        return {'rows': len(rows), 'inside_footprint': sum(area.covers(p) for _, p in rows),
                'closest_footprint_km_approx': min((distance_km(p, area) for _, p in rows), default=None),
                'nearest_time_gap_seconds': min((max((start - t).total_seconds(),
                                                     (t - stop).total_seconds(), 0) for t, _ in rows), default=None)}
    return {'exact': summarize([(t, p) for t, p in records if start <= t <= stop]),
            'expanded_5_min': summarize(records)}


def raw_signal():
    index_url = RF + '/burst_0/echo/zarr.json'
    chunk_url = RF + '/burst_0/echo/c/0/0'
    body, index_receipt = fetch(index_url, 8_192)
    index = json.loads(body)
    packed, chunk_receipt = fetch(chunk_url, 400_000)
    assert index_receipt['http_status'] == chunk_receipt['http_status'] == 200
    assert index['data_type'] == 'complex64'
    assert [item['name'] for item in index['codecs']] == ['bytes', 'zstd']
    shape = index['chunk_grid']['configuration']['chunk_shape']
    expected_bytes = int(np.prod(shape)) * 8
    assert zstandard.frame_content_size(packed) == expected_bytes
    plain = zstandard.ZstdDecompressor().decompress(packed, max_output_size=expected_bytes)
    data = np.frombuffer(plain, dtype='<c8').reshape(shape)
    assert np.isfinite(data).all()
    return {'zarr_metadata': index_receipt, 'raw_chunk': chunk_receipt,
            'array_shape': index['shape'], 'chunk_shape': shape, 'complex_values': data.size,
            'nonzero_complex_values': int(np.count_nonzero(data)),
            'complex_sha256': sha256(plain).hexdigest()}


def irish(provenance):
    full, start, stop, footprint = provenance
    lo = (start - timedelta(minutes=5)).strftime('%Y-%m-%dT%H:%M:%SZ')
    hi = (stop + timedelta(minutes=5)).strftime('%Y-%m-%dT%H:%M:%SZ')
    query = f'time,latitude,longitude,platform_name,cruise&time>={lo}&time<={hi}'
    body, proof = fetch(MARINE + quote(query, safe=',&=:'), 65_536)
    if proof['http_status'] == 404 and b'nRows = 0' in body:
        rows = []
    else:
        assert proof['http_status'] == 200
        rows = list(csv.DictReader(StringIO(body.decode('utf-8'))))[1:]
    positions = [(datetime.fromisoformat(row['time'].replace('Z', '+00:00')),
                  Point(float(row['longitude']), float(row['latitude']))) for row in rows]
    return {'native_product': full, 'receipt': proof, **check_coords(positions, start, stop, footprint)}


def oden_search(provenance):
    full, start, stop, footprint = provenance
    lo, hi = start - timedelta(minutes=5), stop + timedelta(minutes=5)
    first, last = 0, (ODEN_SIZE - 1) // ODEN_WIDTH
    receipts, selected = [], set()

    def read_block(block):
        a = max(0, block * ODEN_WIDTH - 200)
        b = min(ODEN_SIZE - 1, (block + 1) * ODEN_WIDTH + 199)
        content, evidence = fetch(ODEN, b - a + 1, (a, b, ODEN_SIZE))
        receipts.append(evidence)
        hits = [(datetime.strptime(timestamp.decode(), '%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone.utc),
                 tuple(float(v) for v in coordinates.split(b',')))
                for coordinates, timestamp in ODEN_RE.findall(content)]
        # The time index uses consecutive records in the publisher's file order.
        assert hits and all(a[0] <= b[0] for a, b in zip(hits, hits[1:]))
        for t, xy in hits:
            if lo <= t <= hi:
                selected.add((t, xy))
        return hits

    while first <= last:
        middle = (first + last) // 2
        hits = read_block(middle)
        if hits[-1][0] < lo:
            first = middle + 1
        elif hits[0][0] > hi:
            last = middle - 1
        else:
            for neighbor in (middle - 1, middle + 1):
                if 0 <= neighbor <= (ODEN_SIZE - 1) // ODEN_WIDTH:
                    read_block(neighbor)
            break
    records = [(t, Point(xy)) for t, xy in sorted(selected)]
    return {'native_product': full, 'position_clock': 'publisher timestamp, interpreted as UTC',
            'receipts': receipts, **check_coords(records, start, stop, footprint)}


def main():
    parser = ArgumentParser()
    parser.add_argument('ordinary_catalogue', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    common = runpy.run_path(COMMON)
    raw = common['registry'](args.ordinary_catalogue)
    candidates = {}
    for product, area in raw.items():
        _, start, stop = common['parse'](product)
        candidates[product.removesuffix('.SAFE')[-4:]] = (product, common['utc'](start), common['utc'](stop), area)
    f263 = candidates['F263'][3]
    with ThreadPoolExecutor(max_workers=8) as pool:
        ireland = {key: pool.submit(irish, candidates[key]) for key in NAV}
        oden = {key: pool.submit(oden_search, candidates[key]) for key in ODEN_PASSES}
        radar = pool.submit(raw_signal)
        report = {'raw_registry_count': len(raw),
                  'irish_underway': {key: future.result() for key, future in ireland.items()},
                  'geo_eo_oden': {key: future.result() for key, future in oden.items()},
                  'greenland_f263_hh': radar.result(),
                  'public_port_anchor_coverage': {name: sum(area.covers(Point(xy)) for area in raw.values())
                                                  for name, xy in {'Nuuk': (-51.74, 64.17), 'Ny Alesund': (11.93, 78.92),
                                                                   'Longyearbyen': (15.63, 78.22),
                                                                   'Kapisillit DMI tide station': (-50 - 17 / 60, 64 + 26 / 60)}.items()},
                  'f263_covers_kapisillit_dmi_station': f263.covers(Point(-50 - 17 / 60, 64 + 26 / 60)),
                  'f263_nuuk_anchor_distance_km_approx': distance_km(Point(-51.74, 64.17), f263),
                  'new_eligible_vessels': 0, 'new_eligible_area_km2': 0}
    with args.output.open('x', encoding='utf-8') as file:
        file.write(json.dumps(report, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
