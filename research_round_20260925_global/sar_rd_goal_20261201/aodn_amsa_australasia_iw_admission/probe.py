"""Bounded anonymous assessment of the AMSA October 2025 and Port Phillip RAW join."""

import argparse
from datetime import datetime
import io
import json
from pathlib import Path
import struct
from urllib.parse import urlsplit
from xml.etree import ElementTree

import h3
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from shapely.geometry import Point, Polygon, shape


BUCKET = 'https://data-uplift-public.s3.amazonaws.com/'
PREFIX = 'stored/datauplift/amsa/dataset/year=2025/source=cts_srr_10_2025_pt.shp/'
CDSE = 'https://catalogue.dataspace.copernicus.eu/odata/v1/Products'
CDSE_DOWNLOAD = 'https://download.dataspace.copernicus.eu/odata/v1/Products'
REGIONAL = 'https://catalogue.copernicus.gov.au/odata/v1/Products'
CMR = 'https://cmr.earthdata.nasa.gov/search/granules.json'
ANCHOR = (144.91, -37.86)
FIELDS = ['craftID', 'eventDate', 'h3Index', 'type']
PARQUET_BUDGET = 11 * 1024 * 1024
DOCUMENT_LIMIT = 64 * 1024
RADII_SECONDS = [60, 120, 300, 900]


def bounded_response(session, url, limit=DOCUMENT_LIMIT, **kwargs):
    with session.get(url, timeout=25, stream=True, allow_redirects=False, **kwargs) as response:
        body = response.raw.read(limit + 1, decode_content=True)
        if len(body) > limit:
            raise ValueError(f'Body exceeds its budget ({limit} bytes)')
        return response.status_code, response.headers, body


def json_request(session, url, **kwargs):
    status, headers, data = bounded_response(session, url, **kwargs)
    result = json.loads(data) if 'json' in headers.get('Content-Type', '') else {}
    return status, result


class PublicObject:
    def __init__(self, session, url, size):
        self.session = session
        self.url = url
        self.size = size
        self.bytes_read = 0
        self.range_count = 0

    def read_range(self, start, stop):
        size = stop - start
        if not 0 <= start < stop <= self.size or self.bytes_read + size > PARQUET_BUDGET:
            raise ValueError('Planned source ranges exceed the fixed budget')
        status, headers, body = bounded_response(
            self.session, self.url, size, headers={'Range': f'bytes={start}-{stop - 1}'}
        )
        if (
            status != 206
            or headers.get('Content-Range') != f'bytes {start}-{stop - 1}/{self.size}'
            or len(body) != size
        ):
            raise ValueError('Object returned an unexpected byte range')
        self.bytes_read += size
        self.range_count += 1
        return body


def monthly_reports(session):
    status, _, body = bounded_response(
        session, BUCKET, params={'list-type': 2, 'prefix': PREFIX, 'max-keys': 6}
    )
    root = ElementTree.fromstring(body)
    objects = [(entry.findtext('{*}Key'), int(entry.findtext('{*}Size'))) for entry in root.findall('{*}Contents')]
    expected = PREFIX + '0.parquet'
    if status != 200 or len(objects) != 1 or objects[0][0] != expected:
        raise ValueError('The month no longer resolves to the one checked object')
    key, size = objects[0]
    obj = PublicObject(session, BUCKET + key, size)
    if obj.read_range(0, 4) != b'PAR1':
        raise ValueError('Object has no Parquet header')
    tail = obj.read_range(size - 8, size)
    footer_length, magic = struct.unpack('<I4s', tail)
    if magic != b'PAR1':
        raise ValueError('Object has no Parquet footer')
    footer = obj.read_range(size - 8 - footer_length, size - 8)

    # Arrow receives a sparse in-memory reconstruction of just the declared columns.
    sparse = io.BytesIO()
    sparse.write(b'PAR1')
    sparse.seek(size - 8 - footer_length)
    sparse.write(footer + tail)
    parquet = pq.ParquetFile(sparse)
    ranges = []
    for index in range(parquet.metadata.num_row_groups):
        group = parquet.metadata.row_group(index)
        for col in (group.column(j) for j in range(group.num_columns)):
            if col.path_in_schema in FIELDS:
                start = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
                ranges.append((start, start + col.total_compressed_size))
    planned_size = obj.bytes_read + sum(stop - start for start, stop in ranges)
    if len(ranges) != len(FIELDS) * parquet.metadata.num_row_groups or planned_size > PARQUET_BUDGET:
        raise ValueError('Columns cannot be read within the fixed byte budget')
    for start, stop in ranges:
        sparse.seek(start)
        sparse.write(obj.read_range(start, stop))
    parquet = pq.ParquetFile(sparse)
    table = parquet.read(columns=FIELDS).combine_chunks()

    clock = table['eventDate'].cast(pa.int64()).to_numpy()
    craft = table['craftID'].to_numpy()
    indexed_cells = table['h3Index'].chunk(0).dictionary_encode()
    cells = indexed_cells.dictionary.to_pylist()
    cell_indices = indexed_cells.indices.to_numpy()
    # Count only clearly civilian labels in the geographic join and clock audit.
    vessel_type = table['type'].chunk(0).dictionary_encode()
    civilian_prefixes = ('Passenger', 'Cargo ship', 'Tanker', 'Sailing', 'Pleasure', 'Fishing', 'Tug')
    civilian_type = np.array([x.startswith(civilian_prefixes) for x in vessel_type.dictionary.to_pylist()])
    typed_civilian = civilian_type[vessel_type.indices.fill_null(-1).to_numpy()]
    typed_civilian[vessel_type.is_null().to_numpy(zero_copy_only=False)] = False
    clock, craft, cell_indices = clock[typed_civilian], craft[typed_civilian], cell_indices[typed_civilian]
    order = np.lexsort((clock, craft))
    time_ordered = clock[order]
    craft_ordered = craft[order]
    gaps = np.diff(time_ordered)[craft_ordered[1:] == craft_ordered[:-1]]
    positive = gaps[gaps > 0]
    keys = ['craftID', 'eventDate', 'decimalLatitude', 'decimalLongitude', 'h3Index']
    receipt = {
        'object': BUCKET + key,
        'declared_object_bytes': size,
        'bytes_read': obj.bytes_read,
        'successful_range_requests': obj.range_count,
        'source_byte_budget': PARQUET_BUDGET,
        'footer_bytes': footer_length,
        'row_groups': parquet.metadata.num_row_groups,
        'schema': {name: str(parquet.schema_arrow.field(name).type) for name in keys},
        'projection_columns': FIELDS,
        'point_reports_all_labels': table.num_rows,
        'civilian_prefixes': list(civilian_prefixes),
        'civilian_point_reports': len(clock),
        'unique_anonymous_craft_in_month': int(np.unique(craft).size),
        'reports_on_exact_second_grid': int(np.count_nonzero(clock % 1000 == 0)),
        'successive_same_craft_intervals': int(gaps.size),
        'duplicate_craft_and_clock_intervals': int(np.count_nonzero(gaps == 0)),
        'positive_craft_gap_seconds_min_q01_q05_median_q95': [
            float(x / 1000) for x in np.quantile(positive, [0, .01, .05, .5, .95])
        ],
        'positive_craft_gaps_below_seconds': {
            str(cut): int(np.count_nonzero(positive < cut * 1000)) for cut in (60, 300, 900, 3600)
        },
    }
    return receipt, (clock, craft, cells, cell_indices)


def catalogue_scenes(session):
    filters = [
        "Collection/Name eq 'SENTINEL-1'", "startswith(Name,'S1A_IW_RAW')",
        'ContentDate/Start ge 2025-10-01T00:00:00Z', 'ContentDate/Start lt 2025-11-01T00:00:00Z',
        f"OData.CSC.Intersects(area=geography'SRID=4326;POINT({ANCHOR[0]} {ANCHOR[1]})')",
    ]
    status, result = json_request(
        session, CDSE,
        params={'$filter': ' and '.join(filters), '$top': 20, '$orderby': 'ContentDate/Start asc'},
    )
    products = result.get('value', [])
    if status != 200 or '@odata.nextLink' in result or not products:
        raise ValueError(f'Catalogue results could not be confirmed (HTTP {status})')
    if any(not shape(p['GeoFootprint']).covers(Point(*ANCHOR)) for p in products):
        raise ValueError('A published polygon does not contain the anchor')
    return products


def window_audit(product, samples):
    clock, craft, cells, cell_indices = samples
    polygon = shape(product['GeoFootprint'])
    start = datetime.fromisoformat(product['ContentDate']['Start'].replace('Z', '+00:00'))
    end = datetime.fromisoformat(product['ContentDate']['End'].replace('Z', '+00:00'))
    center = start + (end - start) / 2
    relevant = np.abs(clock - center.timestamp() * 1000) <= max(RADII_SECONDS) * 1000
    inside = np.zeros(len(cells), dtype=bool)
    for index in np.unique(cell_indices[relevant]):
        lat_lon = h3.cell_to_boundary(cells[index])
        inside[index] = polygon.covers(Polygon([(lon, lat) for lat, lon in lat_lon]))
    area = relevant & inside[cell_indices]
    deltas = np.abs(clock[area] - center.timestamp() * 1000) / 1000
    craft_in_area = craft[area]
    windows = {}
    for radius in RADII_SECONDS:
        accepted = deltas <= radius
        windows[str(radius)] = {
            'reports': int(np.count_nonzero(accepted)),
            'anonymous_craft': int(np.unique(craft_in_area[accepted]).size),
        }
    during = area & (clock >= start.timestamp() * 1000) & (clock <= end.timestamp() * 1000)
    return {
        'start_utc': start.isoformat(),
        'stop_utc': end.isoformat(),
        'midpoint_utc': center.isoformat(),
        'count_rule': 'H3 resolution-4 boundary fully covered by the nominal catalogue polygon',
        'holdout_utc_window_basis': 'scene-level centre; azimuth burst times not observed',
        'nearest_report_delta_seconds': round(float(np.min(deltas)), 3) if deltas.size else None,
        'reports_inside_nominal_collection_interval': int(np.count_nonzero(during)),
        'windows_s_either_side_of_midpoint': windows,
    }


def test_raw_access(session, product):
    name = product['Name'].removesuffix('.SAFE')
    identifier = product['Id']
    status, result = json_request(session, REGIONAL, params={'$filter': f"startswith(Name,'{name}')", '$top': 5})
    payload_status, headers, body = bounded_response(
        session, f'{CDSE_DOWNLOAD}({identifier})/$value', 4096, headers={'Range': 'bytes=0-4095'}
    )
    error_code = json.loads(body).get('code') if 'json' in headers.get('Content-Type', '') else None
    cmr_status, result_cmr = json_request(
        session, CMR,
        params={'collection_concept_id': 'C1214470561-ASF', 'producer_granule_id': name, 'page_size': 2},
    )
    granules = result_cmr.get('feed', {}).get('entry', [])
    archive_statuses = []
    archive_bytes = 0
    for granule in granules:
        for link in granule.get('links', []):
            destination = urlsplit(link['href'])
            if destination.scheme != 'https' or destination.netloc != 'datapool.asf.alaska.edu':
                continue
            if destination.query or destination.path.split('/')[-1] != name + '.zip':
                continue
            status_asf, asf_headers, data = bounded_response(
                session, link['href'], 4096, headers={'Range': 'bytes=0-4095'}
            )
            archive_statuses.append([destination.netloc, status_asf])
            archive_bytes += len(data) if status_asf == 206 else 0
            redirected = urlsplit(asf_headers.get('Location', ''))
            if 300 <= status_asf < 400 and redirected.scheme == 'https' and redirected.netloc == 'sentinel1.asf.alaska.edu' and not redirected.query:
                status_asf, asf_headers, data = bounded_response(
                    session, redirected.geturl(), DOCUMENT_LIMIT, headers={'Range': 'bytes=0-4095'}
                )
                archive_statuses.append([redirected.netloc, status_asf])
                archive_bytes += len(data) if status_asf == 206 else 0
                if 300 <= status_asf < 400:
                    archive_statuses.append([urlsplit(asf_headers.get('Location', '')).netloc, 'redirect destination'])
    return {
        'regional_exact_prefix_http': status,
        'regional_exact_prefix_hits': len(result.get('value', [])),
        'cdse_4096_byte_probe_http': payload_status,
        'cdse_range_probe_error_code': error_code,
        'cdse_range_probe_payload_bytes': len(body) if payload_status == 206 else 0,
        'asf_cmr_exact_http': cmr_status,
        'asf_cmr_exact_hits': len(granules),
        'asf_archive_http_chain': archive_statuses,
        'asf_range_probe_payload_bytes': archive_bytes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('receipt.json'))
    args = parser.parse_args()
    with requests.Session() as session:
        session.trust_env = False
        session.headers['Accept-Encoding'] = 'identity'
        products = catalogue_scenes(session)
        month, samples = monthly_reports(session)
        catalogues = {}
        for kind in ('RAW', 'GRD'):
            status, result = json_request(
                session, REGIONAL, params={'$filter': f"startswith(Name,'S1A_IW_{kind}')", '$select': 'Id,Name', '$top': 1}
            )
            catalogues[kind] = {'http': status, 'returned_at_most_one': len(result.get('value', []))}
        scenes = {
            p['Name']: {'id': p['Id'], 'reports': window_audit(p, samples), 'raw_access': test_raw_access(session, p)}
            for p in products
        }
    output = {'anchor_lon_lat': list(ANCHOR), 'month': month, 'regional_catalogue_controls': catalogues, 'products': scenes}
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
