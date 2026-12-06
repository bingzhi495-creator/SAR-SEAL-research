"""Verify nominal independent hydrophone overlap and measure a public IW3 control."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import csv
import io
import json
import re
import runpy
from struct import unpack_from
from urllib.parse import quote

import requests
from shapely.geometry import Point, Polygon

HERE = Path(__file__).resolve().parent
CMR = 'https://cmr.earthdata.nasa.gov/search/'
NMDC = 'https://metadata.nmdc.no/metadata-api/landingpage/9ba36b057256fc78a63cabcd59bb0c79'
LOVE_SITE = 'https://loveocean.no/kart-og-data'
OLD_LOVE = 'https://love.equinor.com/'
SMART = 'https://smartbay.marine.ie/data/audio/ICListenRecordings/2024/07/'
CONTROL = '15/icListen_1323_20240715T093654Z.wav'
ERDDAP = 'https://erddap.marine.ie/erddap/tabledap/'
DEUTERO = 'https://raw.githubusercontent.com/Ignasinou/deuteronoise-dataset-preview/817d0f4f7ab28278fb62e5915090f72de9fec8dc/data/'
PREV = HERE.parent / 'norway_2bcb_aquaculture_raw_admission' / 'probe.py'


def read(url, cap, params=None, end=None, status_codes=(200,)):
    headers = {'Accept-Encoding': 'identity'}
    if end is not None:
        headers['Range'] = f'bytes=0-{end}'
    with requests.get(url, params=params, headers=headers, stream=True, allow_redirects=False,
                      timeout=(8, 15)) as response:
        data = response.raw.read(cap + 1, decode_content=True)
        assert len(data) <= cap and response.status_code in status_codes
        receipt = {'url': response.url, 'status': response.status_code, 'bytes': len(data),
                   'sha256': sha256(data).hexdigest(), 'range': response.headers.get('Content-Range')}
        return data, receipt


def utc(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00'))


def query(concept, datatake, begin, end, point, vh):
    source, raw_receipt = read(CMR + 'granules.json', 60_000, {'concept_id': concept})
    row, = json.loads(source)['feed']['entry']
    numbers = [float(value) for value in row['polygons'][0][0].split()]
    raw = Polygon(list(zip(numbers[1::2], numbers[::2])))
    assert raw.is_valid and raw.covers(Point(point))
    source, burst_receipt = read(CMR + 'granules.umm_json', 100_000, {
        'collection_concept_id': 'C2709161906-ASF', 'temporal': f'{begin},{end}',
        'point': ','.join(map(str, point)), 'page_size': 30,
    })
    burst_package = json.loads(source)
    assert burst_package['hits'] == len(burst_package['items']) < 30
    matches = {}
    for item in burst_package['items']:
        umm = item['umm']
        parent, = umm['InputGranules']
        if f'_{datatake}_' not in parent:
            continue
        p, = umm['SpatialExtent']['HorizontalSpatialDomain']['Geometry']['GPolygons']
        geometry = Polygon([(v['Longitude'], v['Latitude']) for v in p['Boundary']['Points']])
        assert geometry.is_valid and geometry.covers(Point(point))
        attrs = {a['Name']: a['Values'][0] for a in umm['AdditionalAttributes']}
        pol = attrs['POLARIZATION']
        assert pol not in matches
        matches[pol] = {'concept': item['meta']['concept-id'], 'burst_key': attrs['BURST_ID_FULL'],
                        'slc_parent': parent, 'catalogue_window_utc': umm['TemporalExtent']['RangeDateTime']}
    assert set(matches) == {'VV', 'VH'} and matches['VH']['concept'] == vh
    assert matches['VH']['burst_key'] == matches['VV']['burst_key']
    return {'raw_concept': concept, 'raw_name': row['producer_granule_id'],
            'raw_time_utc': [row['time_start'], row['time_end']], 'raw_receipt': raw_receipt,
            'site_wgs84': list(point), 'site_in_raw_polygon': True,
            'point_query_receipt': burst_receipt, 'matched_polarizations': matches}


def love():
    result = query('G1618034231-ASF', '031DC6', '2019-06-10T05:28:56Z', '2019-06-10T05:29:41Z',
                   (14 + 23 / 60, 68 + 54 / 60), 'G3053869139-ASF')
    body, catalogue = read(NMDC, 50_000)
    assert b'Creative Commons Attribution 4.0 International' in body and b'S3-Node1.pdf' in body
    portal, portal_receipt = read(LOVE_SITE, 50_000)
    assert b'love.equinor.com' in portal
    try:
        _, old = read(OLD_LOVE, 120_000, status_codes=(200, 301, 302, 403, 404, 410))
    except requests.exceptions.SSLError:
        old = {'url': OLD_LOVE, 'tls_certificate_verification': 'failed'}
    native = runpy.run_path(str(PREV))['exact_native'](12)
    burst_start = utc(result['matched_polarizations']['VH']['catalogue_window_utc']['BeginningDateTime'])
    delta = (utc(native['first_packet_utc']) - burst_start).total_seconds()
    assert native['group'] == 12 and native['swath'] == 'IW3' and abs(delta) < 0.0001
    native['first_packet_minus_catalogue_us'] = round(1e6 * delta)
    native['compressed_echo_bytes'] = sum(row['bytes'] for row in native['receipts']
                                          if '/echo/c/' in row['public_source'])
    native['all_range_reads_bytes'] = sum(row['bytes'] for row in native['receipts'])
    result.update({'public_station_metadata': catalogue, 'portal': portal_receipt, 'legacy_portal': old,
                   'station_metadata_license': 'CC BY 4.0', 'native_control': native,
                   'verified_same_time_hydrophone_file': False})
    return result


def read_wav_header(url):
    data, receipt = read(url, 4096, end=4095, status_codes=(206,))
    assert len(data) == 4096 and data[:4] == b'RIFF' and data[8:12] == b'WAVE'
    return data, receipt


def smartbay():
    result = query('G3157867652-ASF', '06AA71', '2024-07-13T18:23:17Z', '2024-07-13T18:24:08Z',
                   (-(9 + 15.979 / 60), 53 + 13.640 / 60), 'G3157889287-ASF')
    listing, month_receipt = read(SMART, 12_000)
    days = sorted(int(v) for v in re.findall(rb'href="(\d{2})/"', listing))
    assert days and 13 not in days
    _, day = read(SMART + '13/', 2000, status_codes=(404,))
    july15, control_dir = read(SMART + '15/', 180_000)
    files = re.findall(rb'href="(icListen_[^"]+\.wav)"', july15)
    assert files and files[0].decode() in CONTROL
    obj, control_receipt = read_wav_header(SMART + CONTROL)
    assert obj[12:16] == b'fmt '
    codec, channels, hz, _byte_rate, _align, bits = unpack_from('<HHIIHH', obj, 20)
    request = quote('time&time>=2024-07-13T18:21:26Z&time<=2024-07-13T18:24:58Z', safe='&,')
    checks = []
    for endpoint in ('galway_obs_hydrophone', 'smartbay_obs_acoustic'):
        body, receipt = read(ERDDAP + endpoint + '.csv?' + request, 6000, status_codes=(404,))
        assert b'nRows = 0' in body
        checks.append(receipt | {'returned_rows': 0})
    gap = (datetime(2024, 7, 15, 9, 36, 54, tzinfo=timezone.utc) - utc(result['raw_time_utc'][1])).total_seconds()
    result.update({'license': 'CC BY 4.0', 'july_listing': month_receipt, 'available_july_days': days,
                   'july_13_raw_listing': day, 'july_15_control_dir': control_dir, 'erddap_near_time': checks,
                   'july_15_wav_control': control_receipt | {'pcm_encoding': codec, 'channels': channels,
                       'samples_hz': hz, 'bits_per_sample': bits, 'first_object_lag_after_raw_stop_seconds': gap},
                   'verified_same_time_hydrophone_file': False})
    return result


def deuteronoise():
    subfiles = ('BCN_EspaiVela_N/BCN_EspaiVela_N_metadata.csv', 'IT_Venice_QN/IT_Venice_QN_metadata.csv',
                'RO_Constanta_N/RO_Constanta_N.csv')
    summaries = []
    for path in subfiles:
        data, receipt = read(DEUTERO + path, 4096, end=4095, status_codes=(206,))
        table = csv.DictReader(io.StringIO(data.decode('utf-8-sig')), delimiter=';')
        rows = list(table)
        assert len(rows) == 3 and {'start_event', 'end_event', 'audio_file'} <= set(table.fieldnames)
        clock_formats = sorted({len(row['start_event']) for row in rows})
        summaries.append({'source': receipt, 'event_rows': len(rows), 'fields': table.fieldnames,
                          'time_field_string_lengths': clock_formats})
    _, sample = read_wav_header(DEUTERO + 'BCN_EspaiVela_N/babyshark_espaiv_20240717_143020_048.wav')
    return {'label_receipts': summaries, 'wav_control': sample, 'read_only_public_preview': True}


def main():
    with ThreadPoolExecutor(max_workers=3) as pool:
        sources = {name: pool.submit(fn) for name, fn in (
            ('love_2bcb', love), ('smartbay_d3c7', smartbay), ('deuteronoise_preview', deuteronoise))}
        return {'sources': {name: result.result() for name, result in sources.items()},
                'new_formal_scored_area_km2': 0, 'new_verified_ship_count': 0, 'individual_rows_saved': False}


if __name__ == '__main__':
    (HERE / 'receipt.json').write_text(json.dumps(main(), indent=2, sort_keys=True) + '\n', encoding='utf-8')
