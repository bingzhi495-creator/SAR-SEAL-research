"""Read the indexed Danish VDS2RAW footprints without staging imagery or labels."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from time import sleep
from urllib.parse import parse_qs, urlsplit
import json
import re
import struct
import zlib

import requests
from shapely.geometry import Polygon, box


HERE = Path(__file__).resolve().parent
RECORD = 'https://zenodo.org/api/records/7982468'
ARCHIVE = RECORD + '/files/V2RAW.zip/content'
REF = HERE.parent / 'rfinject_full_optical_catalogue_join/earth_search.json'
ZIP_BYTES = 3_846_164_653
COCO_MEMBERS = {'train': (105, 483), 'val': (27, 119), 'test': (34, 93)}
IMAGE = re.compile(r'day([1-8])_g_\d+_coreg\.tif')
PREFIX_BYTES = 16448


def read(url, size, start=None):
    headers = {'Accept-Encoding': 'identity'}
    wanted = None
    if start is not None:
        stop = start + size - 1
        headers['Range'] = f'bytes={start}-{stop}'
        wanted = f'bytes {start}-{stop}/{ZIP_BYTES}'
    for attempt in range(3):
        with requests.get(url, headers=headers, auth=lambda request: request, timeout=(8, 18), stream=True) as r:
            if r.status_code in (500, 502, 503, 504) and attempt < 2:
                continue
            r.raise_for_status()
            if r.url != url or (wanted and (r.status_code != 206 or r.headers.get('Content-Range') != wanted)):
                raise ValueError('Unexpected source or byte range')
            raw = r.raw.read(size + 1, decode_content=True)
            if len(raw) > size or (wanted and len(raw) != size):
                raise ValueError('Source exceeded or did not complete the bounded request')
            return raw, dict(status=r.status_code, bytes=len(raw), sha256=sha256(raw).hexdigest(), content_range=wanted)
    raise RuntimeError('Public archive response did not recover')


def directory():
    metadata, meta_receipt = read(RECORD, 32768)
    record = json.loads(metadata)
    entry, = record['files']
    if (entry['links']['self'] != ARCHIVE or entry['size'] != ZIP_BYTES or not entry['checksum'].startswith('md5:')
            or record['metadata']['license']['id'] != 'cc-by-4.0'):
        raise ValueError('Publisher archive identity or licence changed')
    tail, tail_receipt = read(ARCHIVE, 65557, ZIP_BYTES - 65557)
    end = tail.rfind(b'PK\x05\x06')
    _, disk, directory_disk, disk_count, count, size, offset, comment = struct.unpack_from('<4s4H2LH', tail, end)
    if not (end >= 0 and disk == directory_disk == comment == 0 and disk_count == count == 396
            and size <= 65557 and offset + size + 22 == ZIP_BYTES):
        raise ValueError('Unrecognised or multipart archive footer')
    data, dir_receipt = read(ARCHIVE, size, offset)
    members = {}
    i = 0
    while i < len(data):
        h = struct.unpack_from('<4s6H3L5H2L', data, i)
        _, n, extra, note = h[0], h[10], h[11], h[12]
        name = data[i+46:i+46+n].decode('ascii')
        if h[0] != b'PK\x01\x02' or name in members:
            raise ValueError('Unexpected directory member')
        members[name] = (h[-1], h[8], h[9], h[4], h[7])
        i += 46 + n + extra + note
    if i != len(data) or len(members) != count:
        raise ValueError('Incomplete public archive listing')
    return members, dict(publisher_checksum=entry['checksum'], published_size=ZIP_BYTES,
                         metadata=meta_receipt, end=tail_receipt, directory=dir_receipt)


def local_offsets(h):
    if not h.startswith(b'PK\x03\x04'):
        raise ValueError('Missing byte-scoped ZIP local member header')
    name, extra = struct.unpack_from('<HH', h, 26)
    return 30 + name + extra


def label_metadata(members):
    files, receipts, fields = {}, {}, set()
    time_fields = {'date_captured', 'acquisition_time', 'utc', 'timestamp', 'product', 'datetime', 'date'}
    with_clock = 0
    for split, expected in COCO_MEMBERS.items():
        name = f'V2RAW/annotations/{split}.json'
        start, compressed, size, method, crc = members[name]
        if not 0 < compressed < 35000 or not 0 < size < 120000 or method != 8:
            raise ValueError('Label metadata exceeded its expected range budget')
        header, a = read(ARCHIVE, 30, start)
        payload, b = read(ARCHIVE, compressed, start + local_offsets(header))
        raw = zlib.decompress(payload, -15)
        if len(raw) != size or zlib.crc32(raw) != crc:
            raise ValueError('Label manifest CRC differs from public archive')
        items = json.loads(raw)
        if (len(items['images']), len(items['annotations'])) != expected:
            raise ValueError('Published split totals changed')
        for img in items['images']:
            source = img['file_name']
            match = IMAGE.fullmatch(source)
            if match is None or source in files:
                raise ValueError('Unexpected, non-unique or unindexed source TIFF')
            files[source] = int(match[1])
            fields.update(img)
            with_clock += bool(time_fields & set(img))
        receipts[split] = dict(images=expected[0], boxes=expected[1], reads=[a, b])
    return files, receipts, sorted(fields), with_clock


def geotiff(name, cohort, members):
    loc, possible, _, method, _ = members['V2RAW/imgs/' + name]
    if possible < PREFIX_BYTES or method != 8:
        raise ValueError('Expected original compressed optical tile')
    head, receipt = read(ARCHIVE, PREFIX_BYTES, loc)
    body = zlib.decompressobj(-15).decompress(head[local_offsets(head):], 1 << 17)
    if not body.startswith(b'II*\x00'):
        raise ValueError('Expected original little-endian classic TIFF')
    offset, = struct.unpack_from('<I', body, 4)
    size, = struct.unpack_from('<H', body, offset)
    tags = {}
    for i in range(size):
        part = offset + 2 + 12 * i
        kind, field, count, pointing = struct.unpack_from('<HHII', body, part)
        if kind in (256, 257):
            tags[kind] = struct.unpack_from('<H', body, part + 8)[0] if field == 3 else pointing
        elif kind in (33550, 33922, 34264, 34735):
            dtype = 'H' if kind == 34735 else 'd'
            tags[kind] = struct.unpack_from(f'<{count}{dtype}', body, pointing)
        else:
            tags[kind] = None
    keys = {tag: (location, count, value) for tag, location, count, value in zip(
        tags[34735][4::4], tags[34735][5::4], tags[34735][6::4], tags[34735][7::4], strict=True)}
    if keys.get(2048) != (0, 1, 4326) or keys.get(1025) != (0, 1, 1):
        raise ValueError('Expected the source geographic pixel-area coordinate reference')
    width, height = tags[256], tags[257]
    if 34264 in tags:
        m = tags[34264]
        x, y, u, v, a, b = m[3], m[7], m[0], m[4], m[1], m[5]
    else:
        ri, rj, _, dx, dy, _ = tags[33922]
        u, v, a, b = tags[33550][0], 0, 0, -tags[33550][1]
        x, y = dx - u * ri, dy - b * rj
    # Some released model coordinates use latitude then longitude, others use
    # conventional GIS order. Identify the plausible axis order geographically.
    raw = [(x + u * px + a * py, y + v * px + b * py)
           for px, py in [(0, 0), (width, 0), (width, height), (0, height)]]
    direct = Polygon(raw)
    swapped = Polygon([(lon, lat) for lat, lon in raw])
    if not direct.is_valid or not swapped.is_valid:
        raise ValueError('Invalid source nominal optical footprint')
    north_sea_region = box(-5, 48, 30, 67)
    orientation = [north_sea_region.covers(value.centroid) for value in (direct, swapped)]
    if orientation.count(True) != 1:
        raise ValueError(f'Source axis convention or geographic range ambiguous for {name}: {swapped.bounds}')
    geography, other = (direct, swapped) if orientation[0] else (swapped, direct)
    return cohort, other, geography, {**receipt, 'source_coordinates_reversed': orientation[1], 'has_primary_tiff_datetime': 306 in tags,
                                    'has_exif_or_gps_ifd': 34665 in tags or 34853 in tags,
                                    'transform': 'affine' if 34264 in tags else 'tiepoint_scale'}


def radar():
    dates = []
    rows = json.loads(REF.read_bytes())['queries']
    if len(rows) != 145:
        raise ValueError('Expected existing ordinary and actually available RFInject cohort')
    for row in rows:
        source = row['source']
        fields = source.split('_')
        begin, end = (datetime.strptime(t, '%Y%m%dT%H%M%S').replace(tzinfo=timezone.utc) for t in fields[5:7])
        query = parse_qs(urlsplit(row['receipt']['url']).query)
        [bbox] = query['bbox']
        dates.append((source[-4:], begin, end, box(*[float(v) for v in bbox.split(',')])))
    return dates


def study(full_headers=False):
    members, public_receipt = directory()
    labels, manifests, fields, with_clock = label_metadata(members)
    source_order = [Path(name).name for name in members if Path(name).name in labels]
    sample = source_order if full_headers else [next(name for name in source_order if labels[name] == day) for day in range(1,9)]
    imagery = []
    stopped = None
    for position, name in enumerate(sample):
        if position:
            sleep(0.75)
        try:
            imagery.append(geotiff(name, labels[name], members))
        except requests.HTTPError as exc:
            if exc.response.status_code != 429:
                raise
            stopped = 429
            break
    parts = Counter(day for day, _, _, _ in imagery)
    parents = radar()
    a = datetime(2019, 1, 1, tzinfo=timezone.utc)
    b = datetime(2020, 1, 1, tzinfo=timezone.utc)
    uncertainty = timedelta(seconds=180)
    query = [r for r in parents if r[1] - uncertainty < b and r[2] + uncertainty >= a]
    summary = {}
    for key, start, end, region in query:
        count = sum(geom.intersects(region) for _, _, geom, _ in imagery)
        sensitivity = sum(geom.intersects(region) for _, geom, _, _ in imagery)
        summary[key] = dict(first=start.isoformat(), last=end.isoformat(), confirmed_axis_bbox_overlap=count,
                            swapped_axis_control_overlap=sensitivity)
    verdict = sum(row['confirmed_axis_bbox_overlap'] for row in summary.values())
    tiff = [meta for _, _, _, meta in imagery]
    transferred = sum(x['bytes'] for x in tiff) + sum(x['bytes'] for x in public_receipt.values() if isinstance(x, dict))
    transferred += sum(x['bytes'] for m in manifests.values() for x in m['reads'])
    return dict(original_publisher_year=2019, official_zip=public_receipt, indexed_members=len(members),
                available_tiff_members=sum(k.endswith('.tif') for k in members),
                author_labelled_optical_images=len(labels), label_image_fields=fields, label_lists=manifests,
                optical_images_with_acquisition_clock_in_author_manifest=with_clock,
                optical_tiff_headers_with_datetime=sum(x['has_primary_tiff_datetime'] for x in tiff),
                optical_tiff_headers_with_exif_or_gps_ifd=sum(x['has_exif_or_gps_ifd'] for x in tiff),
                tiff_header_transforms=dict(Counter(x['transform'] for x in tiff)), capture_sequence_counts=dict(parts),
                optical_crop_axes='geographic axis order resolved per TIFF with opposite-order sensitivity',
                optical_headers_requested=len(sample), optical_headers_read=len(imagery),
                optical_prefix_rate_limit_stopped_at_status=stopped,
                geographically_sampled_labelled_images=len(imagery),
                optical_headers_requiring_axis_correcting=sum(x['source_coordinates_reversed'] for x in tiff),
                header_prefix_bytes=sum(x['bytes'] for x in tiff),
                header_prefix_receipts_digest=sha256(''.join(x['sha256'] for x in tiff).encode()).hexdigest(),
                optical_course_positive_control=sum(box(*geom.bounds).contains(geom.centroid) for _, _, geom, _ in imagery),
                accepted_public_network_bytes=transferred, official_raw_catalogue_products=len(parents),
                year_envelope_radar_products=len(query), year_envelope_possible_pairs=len(query) * len(imagery),
                year_envelope_and_nominal_bbox_overlap=summary,
                unresolved_year_overlap_pairs_without_exposure_timestamps=verdict, actually_synchronous_labelled_pairs=0,
                whole_water_adjudication_obtained=False, added_formally_scored_km2=0,
                new_echo_bytes=0, optical_pixel_arrays_read=False)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'receipt.json')
    parser.add_argument('--all-headers', action='store_true')
    args = parser.parse_args()
    args.output.write_bytes((json.dumps(study(args.all_headers), indent=2, sort_keys=True, allow_nan=False) + '\n').encode())
