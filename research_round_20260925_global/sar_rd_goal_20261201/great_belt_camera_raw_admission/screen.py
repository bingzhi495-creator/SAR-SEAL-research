"""Bounded, anonymous reconciliation of Great Belt camera and Sentinel-1 catalogues."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import csv
import io
import json
from pathlib import Path, PurePosixPath
import re
import struct
import zipfile
import zlib

import requests
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union


ZENODO = 'https://zenodo.org'
CAMERA = ZENODO + '/records/21218315/files/cameras.zip'
CAMERA_SIZE = 716_827_300
CMR = 'https://cmr.earthdata.nasa.gov/search/granules.json'
COPERNICUS = 'https://catalogue.dataspace.copernicus.eu/odata/v1/Products'
CDSE_DOWNLOAD = 'https://download.dataspace.copernicus.eu/odata/v1/Products'
DAY = '2025-11-22'
REGION = (10.75, 55.02, 11.36, 55.72)
WKT = 'POLYGON((10.75 55.02,11.36 55.02,11.36 55.72,10.75 55.72,10.75 55.02))'


def read(url, maximum, params=None, span=None, total=None):
    header = {'Accept-Encoding': 'identity'}
    if span:
        header['Range'] = f'bytes={span[0]}-{span[1]}'
    with requests.get(url, params=params, stream=True, headers=header, timeout=(9, 18),
                      auth=lambda prepared: prepared) as response:
        size = int(response.headers.get('Content-Length', '0'))
        content_range = response.headers.get('Content-Range')
        proof = dict(url=response.url, status=response.status_code, content_range=content_range,
                     content_length=size, cmr_hits=response.headers.get('CMR-Hits'), read=0)
        expected = 206 if span else 200
        if response.status_code != expected or size > maximum:
            return b'', proof
        if span and total is not None and content_range != f'bytes {span[0]}-{span[1]}/{total}':
            return b'', proof
        body = response.raw.read(maximum + 1)
        if len(body) > maximum or (span and len(body) != span[1] - span[0] + 1):
            raise ValueError('Unexpected response bytes')
        proof.update(read=len(body), sha256=sha256(body).hexdigest())
        return body, proof


def json_read(url, params=None):
    data, proof = read(url, 900_000, params=params)
    if not data:
        raise ValueError(f'Missing JSON payload: {proof}')
    return json.loads(data), proof


def camera_bytes(low, length):
    attempts = []
    for url in (CAMERA, ZENODO + '/api/records/21218315/files/cameras.zip/content', CAMERA):
        try:
            data, proof = read(url, length, span=(low, low + length - 1), total=CAMERA_SIZE)
        except requests.RequestException as error:
            attempts.append(type(error).__name__)
            continue
        if len(data) == length:
            return data, dict(proof, earlier_errors=attempts)
        attempts.append(str(proof['status']))
    raise ValueError(f'Bounded camera archive range could not be confirmed: {attempts}')


def camera_index():
    tail, tail_proof = camera_bytes(CAMERA_SIZE - 65_536, 65_536)
    end = struct.unpack_from('<4s4H2IH', tail, tail.rindex(b'PK\x05\x06'))
    _, disk, index_disk, local_number, number, size, offset, _ = end
    if disk or index_disk or local_number != number or number == 65535 or size > 2_200_000:
        raise ValueError('Unexpected camera ZIP indexing layout')
    index, index_proof = camera_bytes(offset, size)
    local_tail = struct.pack('<4s4H2IH', b'PK\x05\x06', 0, 0, number, number, size, 0, 0)
    with zipfile.ZipFile(io.BytesIO(index + local_tail)) as archive:
        members = archive.infolist()
    if len(members) != number:
        raise ValueError('Missing member in camera central directory')
    return members, (tail_proof, index_proof)


def camera_member(info, maximum):
    if info.file_size > maximum or info.compress_size > maximum or info.flag_bits & 1:
        raise ValueError('Camera member exceeds the configured bounded read')
    prefix, header_proof = camera_bytes(info.header_offset, 30)
    local = struct.unpack('<4s5H3I2H', prefix)
    if local[0] != b'PK\x03\x04' or local[3] != info.compress_type:
        raise ValueError('Wrong ZIP member local header')
    name_bytes, extra_bytes = local[-2:]
    offset = info.header_offset + 30
    data, proof = camera_bytes(offset, name_bytes + extra_bytes + info.compress_size)
    if data[:name_bytes].decode('utf8') != info.filename:
        raise ValueError('ZIP central and local member names disagree')
    compressed = data[name_bytes + extra_bytes:]
    raw = zlib.decompress(compressed, -15) if info.compress_type == 8 else compressed
    if info.compress_type not in (0, 8) or zlib.crc32(raw) != info.CRC or len(raw) != info.file_size:
        raise ValueError('Camera member type, CRC or size failed')
    return raw, (header_proof, proof)


def epoch(text):
    return datetime.fromisoformat(text.replace('Z', '+00:00')).timestamp()


def utc(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def catalogue():
    start = DAY + 'T00:00:00Z'
    end = DAY + 'T23:59:59Z'
    after = '2025-11-23T00:00:00Z'
    cdse_filter = ("Collection/Name eq 'SENTINEL-1' and ContentDate/Start ge " + start
                   + ' and ContentDate/Start lt ' + after
                   + f" and OData.CSC.Intersects(area=geography'SRID=4326;{WKT}')")
    od_query = {'$filter': cdse_filter, '$select': 'Name,ContentDate,Online,ContentLength,Id', '$top': 100}
    cmr_query = dict(collection_concept_id='C2709161906-ASF', temporal=f'{start},{end}',
                     bounding_box=','.join(map(str,REGION)), page_size=200)
    with ThreadPoolExecutor(2) as executor:
        od_job = executor.submit(json_read, COPERNICUS, od_query)
        bursts_job = executor.submit(json_read, CMR, cmr_query)
    od, od_proof = od_job.result()
    catalogued = od['value']
    if od.get('@odata.nextLink'):
        raise ValueError('Incomplete OData page')
    base = [item for item in catalogued if '_IW_RAW__0' in item['Name']]
    base.sort(key=lambda item: item['ContentDate']['Start'])
    all_bursts, bursts_proof = bursts_job.result()
    bursts = all_bursts['feed']['entry']
    if len(bursts) != int(bursts_proof['cmr_hits']):
        raise ValueError('Incomplete CMR burst page')
    acquisitions = {}
    for product in base:
        name = product['Name']
        spacecraft, *_fields, orbit, take, _identifier = name.split('_')
        acquisitions.setdefault((spacecraft, orbit, take), []).append(product)
    details = []
    footprints = {}
    for (sat, orbit, take), products in acquisitions.items():
        tags = f'_{orbit}_{take}_'
        same_bursts = [b for b in bursts if any(tags in link['href'] for link in b['links'])]
        if not same_bursts:
            raise ValueError('L0 and L1 orbit/datake cross-check failed')
        footprints[orbit] = []
        for burst in same_bursts:
            geometry = []
            for group in burst['polygons']:
                for ring in group:
                    coords = list(map(float, ring.split()))
                    geometry.append(Polygon(zip(coords[1::2], coords[::2])))
            area = unary_union(geometry)
            if area.is_empty or not area.is_valid:
                raise ValueError('CMR burst has no valid named footprint')
            footprints[orbit].append((epoch(burst['time_start']), epoch(burst['time_end']), area))
        bounds = dict(start=min(b['time_start'] for b in same_bursts), end=max(b['time_end'] for b in same_bursts))
        details.append(dict(device=sat, orbit=orbit, datatake=take, region_burst_bounds_utc=bounds,
                            burst_ids=[b['id'] for b in same_bursts],
                            burst_pol_rows=len(same_bursts),
                            swaths=sorted({b['title'].split('_')[2] for b in same_bursts}),
                            products=[dict(name=p['Name'], online=p['Online'], content_date=p['ContentDate'],
                                           archive_bytes=p['ContentLength'], product_id=p['Id']) for p in products]))
    return (dict(cds_receipt=od_proof, cmr_burst_receipt=bursts_proof, acquisitions=details,
                 region_cmr_rows=len(bursts), other_products=len(catalogued) - len(base)), footprints)


def raw_access(details):
    products = [product for acquisition in details for product in acquisition['products']]
    params = [('provider','ASF'), ('page_size',100), *[('producer_granule_id[]',p['name'][:-5]) for p in products]]
    result, cmr_proof = json_read(CMR, params)
    records = {x['producer_granule_id']: x for x in result['feed']['entry']}
    def probe(product):
        name = product['name'][:-5]
        cdse = f"{CDSE_DOWNLOAD}({product['product_id']})/$value"
        cmr = records.get(name, {})
        asf = [x['href'] for x in cmr.get('links',[]) if x['href'].endswith(name + '.zip')
               and x['href'].startswith('https://datapool.asf.alaska.edu/')]
        receipts = []
        for route, url in [('copernicus',cdse), *[('asf',u) for u in sorted(set(asf))]]:
            try:
                _, receipt = read(url, 64, span=(0, 63))
            except requests.RequestException as exc:
                receipt = dict(url=url, error=type(exc).__name__, read=0)
            receipts.append(dict(route=route, **receipt))
        return dict(name=name, nasa_catalogue=cmr.get('id'), probes=receipts)
    with ThreadPoolExecutor(4) as workers:
        return dict(cmr_proof=cmr_proof, products=list(workers.map(probe, products)))


def camera_scope(members, acquisitions, footprints):
    images = {f.filename: f for f in members if f.filename.endswith('.jpg')}
    labels = {f.filename: f for f in members if f.filename.endswith('.txt')}
    metadata_info, = [f for f in members if f.filename == 'metadata.csv']
    metadata, metadata_proof = camera_member(metadata_info, 1_300_000)
    parsed_metadata = csv.DictReader(io.StringIO(metadata.decode('utf-8-sig')))
    metadata_columns = parsed_metadata.fieldnames
    metadata_rows = list(parsed_metadata)
    descriptions = {row['view_footprint'] for row in metadata_rows}
    if len(descriptions) != 2 or any(not d.startswith('Loc: ') or ', View: ' not in d for d in descriptions):
        raise ValueError('Published viewing-field descriptions changed')
    fields = ('bbox_x_center', 'bbox_y_center', 'bbox_width', 'bbox_height')
    proof = {'central_entries': len(members), 'image_files': len(images), 'label_files': len(labels),
             'metadata_rows': len(metadata_rows), 'metadata_columns': metadata_columns,
             'view_metadata_contains_projectable_polygon': False,
             'metadata_receipts': metadata_proof, 'view_summaries': []}
    by_view = {}
    for image in images.values():
        view, typ, name = PurePosixPath(image.filename).parts
        if typ != 'images':
            raise ValueError('Unknown camera image membership')
        t = int(Path(name).stem)
        by_view.setdefault(view,{})[t] = image
    for view, frames in sorted(by_view.items()):
        ts = sorted(frames)
        labelled = {t: labels[f'{view}/labels/{t}.txt'] for t in ts if f'{view}/labels/{t}.txt' in labels}
        sample = dict(view=view, first_utc=utc(ts[0]), last_utc=utc(ts[-1]),
                      frames=len(ts), same_stamp_label_files=len(labelled),
                      same_stamp_nonzero_label_bytes=sum(z.file_size>0 for z in labelled.values()), passes=[])
        for acquisition in acquisitions:
            bounds = acquisition['region_burst_bounds_utc']
            start, end = map(epoch,(bounds['start'], bounds['end']))
            polygons = footprints[acquisition['orbit']]
            distance = lambda t: max(start - t, t - end, 0)
            closest = min(ts, key=lambda t:(distance(t), t))
            live_times = [t for t in ts if start-30 <= t <= end+30]
            labelled_live = [t for t in live_times if t in labelled]
            reads = []
            matched_rows = [r for r in metadata_rows if r['camera'] == view and r['unix_timestamp_img']]
            ordered = sorted(labelled_live,key=lambda t:(distance(t),t))[:2]
            for t in ordered:
                try:
                    raw, receipts = camera_member(labelled[t], 8000)
                except ValueError:
                    reads.append(dict(seconds_before_window=round(start-t,3), read_failed=True))
                    continue
                rows = [row.split() for row in raw.decode('utf-8-sig').splitlines() if row.strip()]
                schema = Counter(len(row) for row in rows)
                for row in rows:
                    if not re.fullmatch(r'\d+',row[0]):
                        raise ValueError('Unexpected first column in bounded camera label')
                    list(map(float,row[1:]))
                expected_rows = [r for r in matched_rows if int(r['unix_timestamp_img']) == t]
                expected = sorted(tuple(float(r[f]) for f in ('yolo_class', *fields))
                                  for r in expected_rows if all(r[f] for f in ('yolo_class', *fields)))
                observed = sorted(tuple(map(float,row)) for row in rows)
                same_boxes = len(expected) == len(observed) and all(len(p)==len(q) and
                    all(abs(x-y) < 1e-5 for x,y in zip(p,q)) for p,q in zip(expected, observed))
                reads.append(dict(seconds_before_window=round(start-t,3), label_rows=len(rows),
                                  coordinates_are_image_box_columns=True,
                                  same_boxes_as_metadata=same_boxes,
                                  column_count_distribution=schema, receipts=receipts))
            overlap = {}
            for radius in (0,30,180):
                near = [r for r in matched_rows if distance(int(r['unix_timestamp_img'])) <= radius]
                ais_rows = [r for r in near if all(r[f] for f in ('MMSI','Longitude','Latitude'))]
                rows_in_same_burst = 0
                rows_in_footprint = 0
                for row in ais_rows:
                    t = int(row['unix_timestamp_img'])
                    point = Point(float(row['Longitude']), float(row['Latitude']))
                    covers = [(first,last) for first,last,area in polygons if area.covers(point)]
                    rows_in_footprint += bool(covers)
                    rows_in_same_burst += any(first <= t <= last for first,last in covers)
                overlap[radius] = dict(metadata_box_rows=sum(all(r[f] for f in fields) for r in near),
                                       ais_linked_rows=len(ais_rows),
                                       distinct_ais_identities=len({r['MMSI'] for r in ais_rows}),
                                       broadcast_delta_abs_seconds=sorted({abs(float(r['time_diff'])) for r in ais_rows}),
                                       ais_points_within_any_catalogue_burst=rows_in_footprint,
                                       ais_points_within_active_catalogue_burst_at_frame_time=rows_in_same_burst)
            sample['passes'].append(dict(orbit=acquisition['orbit'],
                                         nearest_image_seconds_from_burst_window=round(distance(closest),3),
                                         images_in_burst_window=sum(start<=t<=end for t in ts),
                                         images_within_30s=len(live_times),
                                         images_within_180s=sum(distance(t)<=180 for t in ts),
                                         same_stamp_labels_within_30s=len(labelled_live),
                                         nonzero_same_stamp_labels_within_30s=sum(labelled[t].file_size>0 for t in labelled_live),
                                         metadata_worked_by_time_padding_seconds=overlap,
                                         sampled_label_shapes=reads))
        proof['view_summaries'].append(sample)
    return proof


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inventory',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args(argv)
    with args.inventory.open(encoding='utf8',newline='') as fh:
        registry = list(csv.DictReader(fh))
    with ThreadPoolExecutor(2) as executor:
        camera_job = executor.submit(camera_index)
        catalog_job = executor.submit(catalogue)
    cat, footprints = catalog_job.result()
    members, camera_receipts = camera_job.result()
    with ThreadPoolExecutor(2) as executor:
        camera_details = executor.submit(camera_scope, members, cat['acquisitions'], footprints)
        raw_job = executor.submit(raw_access, cat['acquisitions'])
    result = dict(day_utc=DAY, rf_inject_registered_arrays=len(registry),
                  rf_inject_day_arrays=sum(r['date_utc']==DAY for r in registry),
                  official_catalogue=cat, camera_index_receipts=camera_receipts,
                  camera=camera_details.result(), raw_transport=raw_job.result(), raw_or_identity_saved=False)
    args.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
