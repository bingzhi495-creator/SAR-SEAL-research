from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from html import unescape
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.parse import urlencode

import numpy as np
from PIL import Image
import requests
from shapely.geometry import Point, Polygon
import zstandard


PRODUCT = 'S1A_IW_RAW__0SDV_20240813T220557_20240813T220629_055200_06BA72_3AED'
CMR = 'https://cmr.earthdata.nasa.gov/search/granules.json?'
BASE = ('https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/'
        's1a-iw-raw-s-vh-20240813t220557-20240813t220629-055200-06ba72.zarr/burst_25/')
MKN = ('https://www.mkn.gov.my/web/ms/2024/08/14/'
       'kapal-tangki-ditahan-bawa-30000-liter-diesel-tanpa-lesen/')
WIRE = ('https://thesun.my/news/malaysia-news/'
        'labuan-mmea-detains-oil-tanker-carrying-30000-litres-of-diesel-go12854332/')
PHOTO_ROOT = 'https://www.mkn.gov.my/web/wp-content/uploads/sites/3/2024/08/'
PHOTO_FILES = ('MKNS1-19.jpg', 'MKNS2-17.jpg', 'MKNS3-13.jpg')
DAY = '2024-08-13'
MYT = timezone(timedelta(hours=8))
ANCHORS = {'north_of_official_tourism_reference_schematic': (115 + 14/60, 5 + 17/60 + 8.6/60),
           'patau_patau_locality_approximate': (115.2347, 5.2828)}


def get(url, cap, span=None):
    headers = {'Accept-Encoding': 'identity'}
    if span:
        headers['Range'] = f'bytes={span[0]}-{span[1]}'
    with requests.get(url, headers=headers, stream=True, auth=lambda req: req,
                      timeout=(6, 12)) as r:
        r.raise_for_status()
        status = r.status_code
        interval = r.headers.get('Content-Range')
        if span and (status != 206 or not interval.startswith(f'bytes {span[0]}-{span[1]}/')):
            raise ValueError('Server did not honor the public range')
        b = r.raw.read(cap+1, decode_content=True)
    if len(b) > cap or (span and len(b) != span[1]-span[0]+1):
        raise ValueError('Public fetch exceeded fixed cap or was incomplete')
    return b, {'url': url, 'bytes': len(b), 'http_status': status, 'range': interval,
               'sha256': sha256(b).hexdigest()}


def plaintext(b):
    return ' '.join(unescape(re.sub('<[^>]*>', ' ', b.decode('utf-8', errors='replace'))).split())


def catalogue(body):
    records = json.loads(body)['feed']['entry']
    return [{k: row[k] for k in ('id', 'title', 'time_start', 'time_end', 'polygons')} for row in records]


def area(record):
    values = np.fromstring(record['polygons'][0][0], sep=' ').reshape(-1, 2)
    return Polygon(values[:, ::-1])


def with_catalogue_digest(proof, records):
    return proof | {'scientific_fields_sha256': sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()}


def point_query(point):
    params = {'provider': 'ASF', 'short_name': 'SENTINEL-1_BURSTS',
              'temporal': f'{DAY}T22:05:40Z,{DAY}T22:06:45Z',
              'point': f'{point[0]},{point[1]}', 'page_size': 100}
    b, proof = get(CMR+urlencode(params), 24_000)
    records = catalogue(b)
    covered = [r for r in records if area(r).covers(Point(point))]
    assert len(covered) == len(records)
    return records, with_catalogue_digest(proof, records)


def photos():
    def examine(name):
        b, proof = get(PHOTO_ROOT+name, 400_000)
        with Image.open(BytesIO(b)) as pic:
            exif = pic.getexif()
            check = {'jpeg_dimensions': list(pic.size), 'exif_field_count': len(exif),
                     'gps_ifd': bool(exif.get_ifd(34853)),
                     'camera_time_present': bool(exif.get(306) or exif.get_ifd(34665).get(36867)),
                     'standard_xmp_marker_present': b'http://ns.adobe.com/xap/1.0/' in b}
        return proof | check

    with ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(examine, PHOTO_FILES))


def native(metadata, hdr, block):
    ar = json.loads(metadata)
    line = hdr.decode('ascii')
    packet, _ = json.JSONDecoder().raw_decode(line[line.index('{', line.index('"metadata"')):])
    assert (packet['swath_number'], packet['range_decimation'], packet['signal_type_name']) == (11, 11, 'echo')
    assert ar['data_type'] == 'complex64' and [r['name'] for r in ar['codecs']] == ['bytes', 'zstd']
    assert packet['samples_per_line'] == ar['shape'][1] and packet['sync_marker_valid']
    utc = datetime(1980, 1, 6, tzinfo=timezone.utc) + timedelta(seconds=packet['coarse_time']-18,
                                                              microseconds=packet['fine_time']*1e6)
    size = int(np.prod(ar['chunk_grid']['configuration']['chunk_shape']))*8
    assert zstandard.frame_content_size(block) == size
    samples = np.frombuffer(zstandard.ZstdDecompressor().decompress(block, max_output_size=size), dtype='<c8')
    assert np.isfinite(samples).all() and samples.size > 0 and np.any(samples)
    return {'array_shape': ar['shape'], 'first_packet_utc': utc.isoformat(), 'complex_values': samples.size,
            'nonzero_complex_values': int(np.count_nonzero(samples)), 'samples_sha256': sha256(samples).hexdigest()}


def run():
    catalogue_url = CMR+urlencode({'provider': 'ASF', 'producer_granule_id': PRODUCT})
    requests_by_key = {'mkn': (MKN, 180_000), 'wire': (WIRE, 36_000),
                       'malaysian_reference_clock': ('https://mst.sirim.my/', 8000),
                       'labuan_tourism_anchor': ('https://explorelabuan.my/labuhan', 190_000),
                       'raw_catalogue': (catalogue_url, 24_000), 'raw_array': (BASE+'echo/zarr.json', 4096),
                       'raw_packet': (BASE+'zarr.json?initial_labuan=1', 4096, (0, 4095)),
                       'raw_chunk': (BASE+'echo/c/0/0', 330_000)}
    with ThreadPoolExecutor(max_workers=12) as pool:
        meta = {k: pool.submit(get, *v) for k, v in requests_by_key.items()}
        photo_job = pool.submit(photos)
        geo_jobs = {k: pool.submit(point_query, point) for k, point in ANCHORS.items()}
        loaded = {k: future.result() for k, future in meta.items()}
        picture_controls = photo_job.result()
        anchored = {k: job.result() for k, job in geo_jobs.items()}
    bodies = {key: value[0] for key, value in loaded.items()}
    official = plaintext(bodies['mkn'])
    press = plaintext(bodies['wire'])
    assert '14 Ogos 2024' in official and '8.6 batu nautika utara Pulau Labuan' in official
    assert all(s in press for s in ('Monday (Aug 12)', 'at around 2 pm', 'jetty at Patau-Patau', '8.6 nautical miles'))
    assert b'UTC) plus eight hours' in bodies['malaysian_reference_clock']
    assert '5°17′N 115°14′E' in plaintext(bodies['labuan_tourism_anchor'])
    raw = catalogue(bodies['raw_catalogue'])
    start, end = [datetime.fromisoformat(raw[0][k].replace('Z', '+00:00')) for k in ('time_start', 'time_end')]
    assert len(raw) == 2 and all((r['time_start'], r['time_end']) == (raw[0]['time_start'], raw[0]['time_end']) for r in raw)
    # The article provides approximate time and travel towards a dock, but no later berth verification.
    incident = datetime(2024, 8, 12, 14, 0, tzinfo=MYT).astimezone(timezone.utc)
    signal = native(*(bodies[key] for key in ('raw_array', 'raw_packet', 'raw_chunk')))
    vh, = [x for x in anchored['north_of_official_tourism_reference_schematic'][0] if '_VH_' in x['title']]
    assert vh['id'] == 'G3196269231-ASF'
    seconds = (datetime.fromisoformat(signal['first_packet_utc'])-datetime.fromisoformat(vh['time_start'].replace('Z', '+00:00'))).total_seconds()
    assert abs(seconds) < .002
    receipts = {k: v[1] for k, v in loaded.items()}
    receipts['raw_catalogue'] = with_catalogue_digest(receipts['raw_catalogue'], raw)
    return {'raw_native_product': PRODUCT, 'raw_acquisition_utc': [start.isoformat(), end.isoformat()],
            'raw_acquisition_myt': [t.astimezone(MYT).isoformat() for t in (start, end)],
            'mkn_publication_day_myt': '2024-08-14', 'wire_reported_at_event_utc_approx': incident.isoformat(),
            'delta_radar_start_hours_approx': round((start-incident).total_seconds()/3600, 4),
            'ongoing_tow_or_berth_at_acquisition_verified': False,
            'nominal_geometry_checks': {k: {'receipt': proof, 'matched_burst_ids': [v['id'] for v in items],
                                         'inside_raw_parent': area(raw[0]).covers(Point(ANCHORS[k]))}
                                        for k, (items, proof) in anchored.items()},
            'matched_raw_group': 25, 'matched_vh_burst': vh['title'],
            'rfinject_minus_asf_burst_start_seconds': seconds, 'actual_signal': signal,
            'documentary_photo_metadata': picture_controls, 'receipts': receipts,
            'synchronous_vessel_positives_new': 0, 'eligible_scoring_water_area_km2': 0}


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = run()
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
