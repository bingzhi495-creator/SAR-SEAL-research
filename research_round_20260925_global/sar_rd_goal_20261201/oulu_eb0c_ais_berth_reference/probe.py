"""Check existing public Finnish AIS positions against two historical Oulu berth records."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from math import asin, cos, hypot, radians, sin, sqrt
from pathlib import Path
import runpy
from zipfile import ZipFile
import zlib

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
RELEASE = 'https://zenodo.org/records/8112336'
PORT = 'https://meri.digitraffic.fi/api/port-call/v1/port-calls'
LOCATION = 'https://meri.digitraffic.fi/api/ais/v1/locations'
OPENAPI = 'https://meri.digitraffic.fi/swagger/openapi.json'
TRAIL = 'https://api.aistrail.com/v1/sources'
KEYS = {'OR': '102', 'NS': '201'}
# Official port-area points, not surveyed berth positions or a water visibility mask.
ANCHORS = {'OR': (25.41847, 64.99674), 'NS': (25.42316, 65.00331)}
QUAY_LOCK = HERE.parent/'oulu_eb0c_berth_native_windows'/'prelock_refined.json'
RAWDAY = '2021-09-22'
TIMES = {'raw_parent_start': '2021-09-22T15:49:39Z',
         'iw2_start': '2021-09-22T15:49:40.246432Z',
         'iw2_middle': '2021-09-22T15:49:41.802488Z',
         'iw2_end': '2021-09-22T15:49:43.358544Z',
         'public_group1_first_pulse': '2021-09-22T15:49:40.246437Z',
         'public_group1_last_pulse': '2021-09-22T15:49:41.312126Z',
         'raw_parent_end': '2021-09-22T15:50:12Z'}
SITE_WINDOWS = {'OR': ('2021-09-22T15:49:40.798912Z', '2021-09-22T15:49:40.842308Z'),
                'NS': ('2021-09-22T15:49:40.833351Z', '2021-09-22T15:49:40.876747Z')}
SIDE_LIMITS = (15, 30, 90, 180)


def epoch(stamp):
    return datetime.fromisoformat(stamp.replace('Z', '+00:00')).timestamp()


def get(url, params=None, limit=100_000):
    with requests.get(url, params=params, timeout=(7, 14), auth=lambda r:r, stream=True) as response:
        body = response.raw.read(limit + 1, decode_content=True)
        response.raise_for_status()
        if len(body) > limit:
            raise ValueError('Exceeded public metadata byte limit')
        return json.loads(body), dict(url=response.url, status=response.status_code,
                                      bytes=len(body), sha256=sha256(body).hexdigest())


def actual_berths():
    records, receipt = get(PORT, dict(locode='FIOUL', **{'from': '2021-09-20T00:00:00Z',
                                                        'to': '2021-09-26T00:00:00Z'}))
    targets = {}
    for call in records['portCalls']:
        for leg in call['portAreaDetails']:
            area = leg['portAreaCode']
            first, last = leg.get('ata'), leg.get('atd')
            if (area in KEYS and leg['berthCode'] == KEYS[area] and first and last
                    and epoch(first) < epoch(TIMES['raw_parent_start'])
                    and epoch(last) > epoch(TIMES['raw_parent_end'])):
                key = int(call['mmsi'])
                identity = int(call['imoLloyds'])
                if area in targets or identity <= 0:
                    raise ValueError('Unexpected duplicate or unregistered eligible berth call')
                targets[area] = key, identity, (first, last)
    if set(targets) != set(KEYS) or len({item[1] for item in targets.values()}) != len(KEYS):
        raise ValueError('Expected two different registered berth call keys')
    return targets, receipt


def providers():
    near = dict(latitude=65.0, longitude=25.42, radius=1.8)
    initial = int(epoch(TIMES['raw_parent_start']) * 1000)
    last = int(epoch(TIMES['raw_parent_end']) * 1000)
    old, old_receipt = get(LOCATION, near | {'from': initial, 'to': last})
    current, now_receipt = get(LOCATION, near)
    modern_clock = [item['properties']['timestampExternal'] for item in current['features']]
    api, api_receipt = get(OPENAPI)
    parameters = api['paths']['/api/ais/v1/locations']['get']['parameters']
    time_doc = {item['name']: item.get('description') for item in parameters if item['name'] in ('from', 'to')}
    coverage, coverage_receipt = get(TRAIL)
    digitraffic, = [value['coverage'] for value in coverage['sources'] if value['id'] == 'digitraffic']
    return dict(fintraffic_openapi=api_receipt, location_time_parameter_descriptions=time_doc,
                locations_2021=dict(old_receipt, count=len(old['features'])),
                locations_current=dict(now_receipt,count=len(modern_clock),
                                       min_external_ms=min(modern_clock, default=None),
                                       max_external_ms=max(modern_clock, default=None)),
                ais_trail_metadata=coverage_receipt, ais_trail_digitraffic_date_range=digitraffic)


def cache_members(cache):
    release_helper = runpy.run_path(str(HERE.parent/'independent_public_coastal_pairs'/'daily_archive.py'))
    record = json.loads((cache/'record.bin').read_bytes())
    entry, = record['files']
    total = entry['size']
    if record['metadata']['license']['id'] != 'cc-by-4.0' or total != 43_556_570_046:
        raise ValueError('Local release metadata differs from the official public archive')
    directory = release_helper['ArchiveDirectory']((cache/'end.bin').read_bytes(), total)
    cleaned = {}
    receipts = {}
    with ZipFile(directory) as archive:
        for kind in ('location', 'metadata'):
            member, = [item for item in archive.infolist() if item.filename.endswith(f'/{RAWDAY}-{kind}.csv')]
            path = cache/f'{RAWDAY}-{kind}.deflate'
            compressed = path.read_bytes()
            data = zlib.decompress(compressed, -15)
            if (len(compressed), len(data), zlib.crc32(data)) != (member.compress_size, member.file_size, member.CRC):
                raise ValueError('Cached daily member did not match ZIP central directory and CRC')
            cleaned[kind] = io.BytesIO(data)
            receipts[kind] = dict(compressed_bytes=len(compressed), uncompressed_bytes=len(data), crc32=member.CRC)
    return cleaned, receipts


def distance(x, y, lon, lat):
    x, y, lon, lat = map(radians, (x, y, lon, lat))
    h = sin((lat-y)/2)**2 + cos(y)*cos(lat)*sin((lon-x)/2)**2
    return 12_742_000 * asin(sqrt(h))


def quay_offsets(point, quay):
    longitude, latitude = quay['position_lonlat_deg']
    d_east = 6_371_000 * radians(point[0] - longitude) * cos(radians(latitude))
    d_north = 6_371_000 * radians(point[1] - latitude)
    angle = radians(quay['water_bearing_deg'])
    return dict(approx_distance_to_quay_midpoint_m=round(hypot(d_east,d_north),1),
                approx_signed_water_normal_distance_m=round(d_east*sin(angle)+d_north*cos(angle),1),
                approx_axis_absolute_offset_from_midpoint_m=round(abs(d_east*cos(angle)-d_north*sin(angle)),1))


def brackets(series, time):
    keys = sorted(series)
    pivot = bisect_left(keys, time)
    if pivot == 0 or pivot == len(keys):
        return None
    low = keys[pivot - 1]
    up = keys[pivot]
    if up == time:
        if pivot + 1 == len(keys):
            return None
        up = keys[pivot + 1]
    if len(series[low]) != 1 or len(series[up]) != 1:
        return None
    return time-low,up-time,next(iter(series[low])),next(iter(series[up]))


def per_clock(series, area, quay):
    events = {}
    window_first, window_last = SITE_WINDOWS[area]
    for clock_name, stamp in (TIMES | {'native_local_64_first': window_first,
                                      'native_local_64_last': window_last}).items():
        crossing = brackets(series, epoch(stamp))
        if crossing is None:
            events[clock_name] = None
            continue
        lo, up, left, right = crossing
        assign = [window for window in SIDE_LIMITS if max(lo,up) <= window]
        coord = tuple(a + (b-a)*lo/(lo+up) for a,b in zip(left,right))
        distance_area = distance(*coord, *ANCHORS[area])
        other, = set(ANCHORS) - {area}
        events[clock_name] = dict(left_seconds=round(lo, 6), right_seconds=round(up, 6),
                                  maximum_two_positions_separation_m=round(distance(*left, *right), 3),
                                  match_nominal_area_radii_m=[n for n in (150, 250, 350, 500) if distance_area <= n],
                                  named_area_is_closer_than_other=distance_area < distance(*coord, *ANCHORS[other]),
                                  sides_within_seconds=assign, **quay_offsets(coord,quay))
    return events


def read_positions(cache, targets, quays):
    datasets, receipts = cache_members(cache)
    static = pd.read_csv(datasets["metadata"], header=None, usecols=[2,4,5])
    resolved = {}
    for area, (port_key, imo, interval) in targets.items():
        corroborating_keys = set(static.loc[static[4] == imo, 2].dropna().astype(int))
        alternatives = ({'port_registered_position_key': port_key} if port_key else {})
        if len(corroborating_keys) == 1:
            archive_key, = corroborating_keys
            if archive_key != port_key:
                alternatives['author_archive_unique_imo_link'] = archive_key
        resolved[area] = (alternatives, imo, interval, len(corroborating_keys))
    mmsis = {key for options, *_ in resolved.values() for key in options.values()}
    subset_rows = defaultdict(list)
    wide_beg = epoch(TIMES['raw_parent_start']) - 180
    wide_end = epoch(TIMES['raw_parent_end']) + 180
    day_rows = 0
    nearby_beg = epoch(TIMES['raw_parent_start'])
    nearby_end = epoch(TIMES['raw_parent_end'])
    exact = {area:set() for area in ANCHORS}
    neartime = {area:set() for area in ANCHORS}
    burst_reports = {area:set() for area in ANCHORS}
    spatial_count = defaultdict(int)
    burst_begin = epoch(TIMES['iw2_start'])
    burst_end = epoch(TIMES['iw2_end'])
    spans = defaultdict(lambda:[float('inf'),float('-inf'),0])
    for rows in pd.read_csv(datasets['location'], header=None, usecols=[0,1,2,3,4], chunksize=150_000):
        day_rows += len(rows)
        for key, group in rows[rows[2].isin(mmsis)].groupby(2):
            span = spans[int(key)]
            span[0] = min(span[0],float(group[1].min()/1000))
            span[1] = max(span[1],float(group[1].max()/1000))
            span[2] += len(group)
        around = rows[rows[1].between(wide_beg*1000, wide_end*1000)]
        for sec, ms, key, lon, lat in around.itertuples(index=False,name=None):
            key = int(key)
            recv = ms/1000
            if key in mmsis:
                subset_rows[key].append((sec,recv,lon,lat))
            if not (-180 <= lon <= 180 and -90 <= lat <= 90):
                continue
            for area, anchor in ANCHORS.items():
                if distance(lon,lat,*anchor) <= 350:
                    spatial_count[area] += 1
                    neartime[area].add(key)
                    if nearby_beg <= recv <= nearby_end:
                        exact[area].add(key)
                    if burst_begin <= recv <= burst_end:
                        burst_reports[area].add(key)

    def summarize_track(key, area, imo):
        quay = quays[area+KEYS[area]]
        author_imo = set(int(item) for item in static[static[2] == key][4].dropna() if item > 0)
        type_values = [int(item) for item in static[static[2] == key][5].dropna().unique()]
        classes = {'passenger' if v in range(60,70) else 'cargo' if v in range(70,80)
                   else 'tanker' if v in range(80,90) else 'tug' if v==52 else 'fishing' if v==30
                   else 'unconfirmed' for v in type_values}
        recv_series = defaultdict(set)
        sent_series = defaultdict(set)
        for sec, received, lon, lat in subset_rows[key]:
            if not (-180 <= lon <= 180 and -90 <= lat <= 90):
                continue
            recv_series[received].add((lon,lat))
            if 0 <= sec < 60:
                reported = (received//60)*60 + sec
                reported += round((received-reported)/60)*60
                if -1 <= received-reported <= 5:
                    sent_series[reported].add((lon,lat))
        min_clock, max_clock, n_day = spans[key]
        day_bounds = [datetime.fromtimestamp(t, timezone.utc).isoformat() for t in (min_clock, max_clock)] if n_day else None
        direct_reports = [
            dict(received_minus_iw2_start_seconds=round(t - burst_begin, 6),
                 within_named_350_m_disc=distance(*point,*ANCHORS[area]) <= 350,
                 within_named_250_m_disc=distance(*point,*ANCHORS[area]) <= 250,
                 **quay_offsets(point,quay))
            for t in sorted(recv_series) if nearby_beg <= t <= nearby_end
            for point in recv_series[t] if len(recv_series[t]) == 1
        ]
        return dict(ais_static_imo_agrees_uniquely=author_imo=={imo},
                         stable_civil_category=next(iter(classes)) if len(classes)==1 else None,
                         day_position_count=n_day, day_receiver_utc_span=day_bounds,
                         location_rows_within_padded_parent=len(subset_rows[key]),
                         parent_receive_positive_count=sum(nearby_beg<=t<=nearby_end for t in recv_series),
                         direct_reports_in_radar_interval=direct_reports,
                         receiver_clock=per_clock(recv_series,area,quay), on_device_reported_second=per_clock(sent_series,area,quay))

    keys = [dict(area=area, berth=KEYS[area], actual_event_interval_utc=interval,
                 keys_sharing_imo_in_author_metadata=possible,
                 position_key_comparisons={method:summarize_track(key, area, imo)
                                           for method, key in options.items()})
            for area, (options, imo, interval, possible) in sorted(resolved.items())]
    observations = {
        area: dict(padded_unique_broadcast_keys=len(neartime[area]),
                   raw_parent_interval_unique_broadcast_keys=len(exact[area]),
                   iw2_interval_unique_broadcast_keys=len(burst_reports[area]),
                   padded_rows=spatial_count[area])
        for area in ANCHORS
    }
    return dict(daily_cache_members=receipts, whole_day_dynamic_rows=day_rows, whole_day_static_rows=len(static),
                counts_within_distinct_350_m_port_area_discs=observations,
                independent_of_sar_receive=True, new_independent_receiving_network=False, berth_aggregates=keys)


def main(cache, quay_lock=QUAY_LOCK):
    quay_bytes = quay_lock.read_bytes()
    with ThreadPoolExecutor(2) as pool:
        p = pool.submit(providers)
        targets, port_receipt = actual_berths()
        result = read_positions(cache,targets,json.loads(quay_bytes)['quays'])
        source_receipts = p.result()
    return dict(author_release=RELEASE, reference_times_utc=TIMES, local_native_64_window_utc=SITE_WINDOWS, port_calls=port_receipt,
                earlier_public_quay_geometry_sha256=sha256(quay_bytes).hexdigest(),
                checked_source_alternatives=source_receipts, **result,
                scored_water_km2=0, scored_detections=0, optical_bytes_read=0,
                exact_hull_geometry_available=False, ais_fleet_census_available=False,
                no_new_daily_archive_download=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('ordinary_daily_cache', type=Path)
    parser.add_argument('receipt', type=Path)
    parser.add_argument('--ordinary-quay-lock', type=Path, default=QUAY_LOCK)
    args = parser.parse_args()
    args.receipt.write_text(json.dumps(main(args.ordinary_daily_cache, args.ordinary_quay_lock),indent=2,allow_nan=False)+'\n',encoding='utf-8')
