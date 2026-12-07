"""Screen three independent civil observation collections against known readable IW parents."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from struct import unpack_from
from urllib.parse import parse_qs, urlparse
import zipfile
import zlib

import requests
from bs4 import BeautifulSoup
from shapely.geometry import Polygon, box


HERE = Path(__file__).resolve().parent
INVENTORY = HERE.parent / 'rfinject_full_optical_catalogue_join' / 'earth_search.json'
MAR_DOI = 'https://api.datacite.org/dois/10.57760/sciencedb.35872'
MAR_SCHEMA = 'https://raw.githubusercontent.com/wyt1004/MarScenes3D/HEAD/docs/ANNOTATION_FORMATS.md'
THAMES_RECORD = 'https://api.figshare.com/v2/articles/26144536'
THAMES_INDEX = 'https://ndownloader.figshare.com/files/47367916'
THAMES_TRAIN = 'https://ndownloader.figshare.com/files/47367931'
OGC_REPORT = 'https://docs.ogc.org/per/24-040r1.html'
CMR = 'https://cmr.earthdata.nasa.gov/search/granules.json'
CAB1 = 'S1B_IW_RAW__0SDV_20201227T060640_20201227T060713_024884_02F5F6_CAB1'
SOLENT_BOUNDS = (-2.2, 50.4, -0.7, 51.1)
OBSERVATIONS = {
    'marscenes3d': ((120.5, 28.0, 123.8, 31.5), (
        ('20240823T013000', '20240823T093000'), ('20240824T013000', '20240824T093000'))),
    'thames': ((-1.0, 51.0, 1.6, 52.0), None),
    'solent': (SOLENT_BOUNDS, (('20240801T000000', '20240831T235959'),)),
}
MAX_BODY = 8_000_000


def fetch(url, limit=70_000, span=None, object_size=None, params=None):
    headers = {'Accept-Encoding': 'identity'}
    if span is not None:
        start, end = span
        headers['Range'] = f'bytes={start}-{end}'
        params = {'start': start}
    with requests.get(url, params=params, headers=headers, timeout=(8, 25), stream=True) as response:
        response.raise_for_status()
        expected_status = 200 if span is None else 206
        if response.status_code != expected_status:
            raise ValueError(f'Unexpected HTTPS status {response.status_code} from {url}')
        if span is not None and response.headers.get('Content-Range') != f'bytes {start}-{end}/{object_size}':
            raise ValueError(f'Unexpected ZIP range from {url}')
        body = response.raw.read(limit + 1, decode_content=True)
        if len(body) > limit or (span is not None and len(body) != end - start + 1):
            raise ValueError(f'Unexpected body size from {url}')
        return body, dict(http=expected_status, bytes=len(body), sha256=sha256(body).hexdigest(),
                          url=url, query=params, range=span)


def screen(inventory):
    raw = inventory.read_bytes()
    table = json.loads(raw)
    parents = {}
    for query in table['queries']:
        name = query['source']
        times = re.search(r'_(\d{8}T\d{6})_(\d{8}T\d{6})_', name).groups()
        (bounds,) = parse_qs(urlparse(query['receipt']['url']).query)['bbox']
        parents[name] = (box(*map(float, bounds.split(','))), times)
    if len(parents) != 145 or len(table['queries']) != 145 or table['failures']:
        raise ValueError('Expected the checked 145-parent ordinary catalogue receipt')
    out = {}
    for key, (bounds, windows) in OBSERVATIONS.items():
        region = box(*bounds)
        geographic = []
        temporal = []
        joint = []
        for name, (footprint, (t0, t1)) in parents.items():
            time_ok = windows is not None and any(t0 <= end and start <= t1 for start, end in windows)
            if time_ok:
                temporal.append(name)
            if footprint.intersects(region):
                geographic.append(name)
                if time_ok:
                    joint.append(name)
        out[key] = dict(search_bounds_lonlat=bounds, utc_windows=windows,
                        geographic_candidates=geographic,
                        temporal_candidates=temporal if windows is not None else None,
                        joint_candidates=joint)
    return out, dict(parents=len(parents), source_sha256=sha256(raw).hexdigest())


def marscenes3d():
    blob, record_receipt = fetch(MAR_DOI)
    a = json.loads(blob)['data']['attributes']
    schema, schema_receipt = fetch(MAR_SCHEMA)
    example = re.search(rb'^vessel [^\r\n]+', schema, re.MULTILINE).group().split()
    if len(example) != 15:
        raise ValueError('Unexpected published annotation schema example')
    reference_stamp = 1724390552836821915
    seconds, ns = divmod(reference_stamp, 10**9)
    stem_utc = datetime.fromtimestamp(seconds, timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')
    return dict(metadata=record_receipt, schema=schema_receipt,
                rights=[claim['rights'] for claim in a['rightsList']],
                schema_example_label=example[0].decode(), schema_example_fields=len(example),
                stem_ns_from_article=reference_stamp, stem_utc_arithmetic=f'{stem_utc}.{ns:09d}Z',
                direct_archive_label_rows_read=0)


def thames_labels(object_size):
    """Read only the beginning of the first nested, deflated training label archive."""
    end_body, end_receipt = fetch(THAMES_TRAIN, limit=512,
                                  span=(object_size - 512, object_size - 1), object_size=object_size)
    (header_offset,) = {unpack_from('<I', end_body, match.start() - 4)[0]
                        for match in re.finditer(rb'training/label_2[.]zip', end_body)}
    body, member_receipt = fetch(THAMES_TRAIN, limit=160_000,
                                 span=(header_offset, header_offset + 159_999), object_size=object_size)
    if not body.startswith(b'PK\x03\x04') or unpack_from('<H', body, 8)[0] != zipfile.ZIP_DEFLATED:
        raise ValueError('Unexpected outer ZIP local header')
    name_length, extra_length = unpack_from('<HH', body, 26)
    if body[30:30 + name_length] != b'training/label_2.zip':
        raise ValueError('Unexpected outer ZIP member')
    decoded = zlib.decompressobj(-15).decompress(body[30 + name_length + extra_length:], 300_000)
    rows = []
    cursor = 0
    examined = 0
    while decoded[cursor:cursor + 4] == b'PK\x03\x04' and examined < 24:
        flags, method = unpack_from('<HH', decoded, cursor + 6)
        crc, compressed_length, length, n, e = unpack_from('<IIIHH', decoded, cursor + 14)
        name = decoded[cursor + 30:cursor + 30 + n]
        start = cursor + 30 + n + e
        if flags & 8:
            if method != zipfile.ZIP_DEFLATED:
                raise ValueError('Unexpected compression for a nested ZIP descriptor')
            decoder = zlib.decompressobj(-15)
            payload = decoder.decompress(decoded[start:], 32_768)
            if not decoder.eof:
                break
            stop = len(decoded) - len(decoder.unused_data)
            if decoded[stop:stop + 4] != b'PK\x07\x08':
                raise ValueError('Expected a signed nested ZIP data descriptor')
            crc, compressed_length, length = unpack_from('<III', decoded, stop + 4)
            if stop - start != compressed_length:
                raise ValueError('Nested ZIP data descriptor reported a different compressed length')
            cursor = stop + 16
        else:
            stop = start + compressed_length
            if stop > len(decoded) or method != zipfile.ZIP_STORED:
                raise ValueError('Unexpected nested ZIP header')
            payload = decoded[start:stop]
            cursor = stop
        if len(payload) != length or zlib.crc32(payload) != crc:
            raise ValueError('A nested label file failed CRC validation')
        if name.endswith(b'.txt'):
            examined += 1
            rows.extend(line.split() for line in payload.splitlines() if line.split())
    if not rows:
        raise ValueError('Expected actual per-object annotation rows')
    return dict(archive_tail=end_receipt, member_prefix=member_receipt, crc_checked_label_files=examined,
                nonempty_rows=len(rows), categories=sorted({row[0].decode() for row in rows}),
                row_field_counts=sorted({len(row) for row in rows}),
                absolute_utc_in_these_fields=False, redistribution_license_verified=False)


def thames():
    blob, catalogue_receipt = fetch(THAMES_RECORD)
    files = json.loads(blob)['files']
    training, = [record for record in files if record['download_url'] == THAMES_TRAIN]
    blob, index_receipt = fetch(THAMES_INDEX)
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        ids = {Path(name).stem: archive.read(name).splitlines()
               for name in archive.namelist() if name.endswith('.txt')}
    if not all(re.fullmatch(rb'\d{5}', entry) for values in ids.values() for entry in values):
        raise ValueError('Unexpected KITTI-style identifiers')
    return dict(catalogue=catalogue_receipt, public_index=index_receipt,
                split_id_counts={split: len(values) for split, values in sorted(ids.items())},
                split_ids_have_utc=False, training_labels=thames_labels(training['size']))


def solent():
    html, report_receipt = fetch(OGC_REPORT, limit=MAX_BODY)
    soup = BeautifulSoup(html, 'html.parser')
    section = soup.find(id='_1f73e49f-59c3-4248-b6ab-db6035ba3f1c').parent
    section_text = section.get_text(' ', strip=True)
    for marker in ('In August 2024', 'Coordinated Universal Time (UTC)', 'Lepe Spit', '3 and 10 minutes'):
        if marker not in section_text:
            raise ValueError(f'OGC maritime section no longer contains {marker}')
    direct = [item['href'] for item in section.find_all('a', href=True)
              if urlparse(item['href']).path.lower().endswith(('.mp4', '.vmt', '.gpx', '.csv'))]
    blob, cmr_receipt = fetch(CMR, params=dict(collection_concept_id='C1327985647-ASF',
                                               producer_granule_id=CAB1))
    entry, = json.loads(blob)['feed']['entry']
    if entry['producer_granule_id'] != CAB1:
        raise ValueError('NASA CMR response returned an unexpected RAW mother acquisition')
    (encoded,) = entry['polygons'][0]
    coordinates = [float(value) for value in encoded.split()]
    raw = Polygon(zip(coordinates[1::2], coordinates[::2]))
    return dict(report=report_receipt, independent_sensor_vessels_reported=1,
                timing_precision_statement_seconds=2, independently_read_gps_rows=0, independently_read_video_frames=0,
                report_direct_media_or_gps_assets=direct, raw_cmr=cmr_receipt, raw_exact_cmr_id=entry['id'],
                raw_exact_begin_utc=entry['time_start'], raw_exact_end_utc=entry['time_end'],
                raw_exact_polygon_intersects_solent_search_box=raw.intersects(box(*SOLENT_BOUNDS)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, default=INVENTORY)
    parser.add_argument('--output', type=Path, default=HERE / 'receipt.json')
    args = parser.parse_args()
    candidates, inventory = screen(args.inventory)
    with ThreadPoolExecutor(max_workers=3) as executor:
        sources = dict(zip(OBSERVATIONS, executor.map(lambda function: function(), (marscenes3d, thames, solent))))
    if any(group['joint_candidates'] for group in candidates.values()):
        raise ValueError('A joint candidate requires a funded new admission audit')
    if sources['solent']['raw_exact_polygon_intersects_solent_search_box']:
        raise ValueError('The CMR Solent geometry no longer agrees with the screened negative')
    result = dict(inventory=inventory, screen=candidates, public_observation_reads=sources,
                  new_science_echo_bytes_read=0, new_paired_bursts=0,
                  formally_scorable_water_km2=0.0, certified_complete_vessel_coverage=False)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
