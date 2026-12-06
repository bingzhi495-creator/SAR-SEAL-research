"""Join anonymous civilian CSIRO research-ship GPS fixes to nominal Sentinel-1 IW RAW footprints."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import sys

import numpy as np
import requests
from shapely import wkt
from shapely.geometry import Point, box, shape


WFS = 'https://www.cmar.csiro.au/geoserver/mnf/ows'
CDSE = 'https://catalogue.dataspace.copernicus.eu/odata/v1/Products'
STAC = 'https://earth-search.aws.element84.com/v1/search'
V06 = 'IN2025_V06'
T01 = 'IN2025_T01'
SCOPES = {
    V06: ((151.88, -25.75, 156.8, -17.28), '2025-10-10', '2025-11-14'),
    T01: ((146.8, -43.2, 154.4, -26.5), '2025-11-19', '2025-11-28'),
}
GPS_PAD = timedelta(seconds=60)
TOTAL_GPS_LIMIT = 3 * 1024 * 1024


def get(url, limit, **kwargs):
    with requests.Session() as session:
        session.trust_env = False
        session.headers['Accept-Encoding'] = 'identity'
        with session.get(url, timeout=25, stream=True, allow_redirects=False, **kwargs) as response:
            data = response.raw.read(limit + 1, decode_content=True)
            if len(data) > limit:
                raise ValueError(f'Response exceeded the {limit}-byte limit')
            response.raise_for_status()
            return response.headers, data


def utc(value):
    result = datetime.fromisoformat(value.replace('Z', '+00:00'))
    return result.replace(tzinfo=timezone.utc) if result.tzinfo is None else result.astimezone(timezone.utc)


def catalogue(voyage):
    bounds, start, end = SCOPES[voyage]
    region = box(*bounds).wkt
    filters = ["Collection/Name eq 'SENTINEL-1'", "contains(Name,'_IW_RAW')",
               f'ContentDate/Start ge {start}T00:00:00Z', f'ContentDate/Start lt {end}T00:00:00Z',
               f"OData.CSC.Intersects(area=geography'SRID=4326;{region}')"]
    _, data = get(CDSE, 64 * 1024, params={'$filter': ' and '.join(filters), '$select': 'Name,Id,ContentDate,GeoFootprint',
                                         '$count': 'true', '$top': 150, '$orderby': 'ContentDate/Start asc'})
    doc = json.loads(data)
    if doc['@odata.count'] != len(doc['value']) or '@odata.nextLink' in doc:
        raise ValueError('The scene query did not return a complete inventory')
    return doc['value'], len(data)


def read_track(voyage, limit, interval=None):
    current = voyage == V06
    clock_field = 'DATE_TIME_UTC' if current else 'DATE_TIME'
    fields = [clock_field, 'LATITUDE_DEGNORTH', 'LONGITUDE_DEGEAST', 'GPS_QC'] if current else [clock_field, 'GEO_LOCATION']
    params = {'service': 'WFS', 'version': '1.0.0', 'request': 'GetFeature', 'typeName': f'mnf:{voyage}_VOYAGE',
              'outputFormat': 'CSV', 'maxFeatures': limit, 'propertyName': ','.join(fields), 'sortBy': clock_field + ' A'}
    if interval:
        start, end = [x.strftime('%Y-%m-%d %H:%M:%S') for x in interval]
        params['CQL_FILTER'] = f"{clock_field} BETWEEN '{start}' AND '{end}'"
    ceiling = 24 * 1024 if interval else 1400 * 1024
    headers, data = get(WFS, ceiling, params=params)
    if 'text/csv' not in headers.get('Content-Type', ''):
        raise ValueError('CSIRO did not return a WFS CSV')
    rows = list(csv.DictReader(io.StringIO(data.decode('utf-8'))))
    if len(rows) >= limit:
        raise ValueError('The WFS maxFeatures limit was reached')
    if current:
        fixes = [(utc(row[clock_field]), Point(float(row['LONGITUDE_DEGEAST']), float(row['LATITUDE_DEGNORTH'])))
                 for row in rows if row['GPS_QC'] == '0' and row['LONGITUDE_DEGEAST'] and row['LATITUDE_DEGNORTH']]
    else:
        fixes = [(utc(row[clock_field]), wkt.loads(row['GEO_LOCATION'])) for row in rows if row['GEO_LOCATION']]
    if any(point.geom_type != 'Point' for _, point in fixes):
        raise ValueError('Expected onboard position points')
    return fixes, len(data)


def merged_windows(scenes):
    windows = []
    for scene in scenes:
        first = utc(scene['ContentDate']['Start']) - GPS_PAD
        last = utc(scene['ContentDate']['End']) + GPS_PAD
        if windows and first <= windows[-1][1]:
            windows[-1] = (windows[-1][0], max(last, windows[-1][1]))
        else:
            windows.append((first, last))
    return windows


def measure(scenes, fixes):
    outcome = []
    for scene in scenes:
        nominal = shape(scene['GeoFootprint'])
        first, last = [utc(scene['ContentDate'][k]) for k in ('Start', 'End')]
        nearby = [(stamp, point) for stamp, point in fixes if first - GPS_PAD <= stamp <= last + GPS_PAD]
        inside = [(stamp, point) for stamp, point in nearby if nominal.covers(point)]
        centered = [(stamp, point) for stamp, point in inside if first <= stamp <= last]
        pre = [stamp for stamp, _ in inside if stamp <= first]
        post = [stamp for stamp, _ in inside if stamp >= last]
        anchor = min(inside, key=lambda row: abs((row[0] - (first + (last-first)/2)).total_seconds())) if inside else None
        outcome.append(({
            'name': scene['Name'], 'id': scene['Id'], 'scene_time': scene['ContentDate'],
            'fixes_time_window_with_padding': len(nearby), 'fixes_inside_nominal_polygon_with_padding': len(inside),
            'fixes_inside_nominal_polygon_during_collection_interval': len(centered),
            'has_both_pre_start_and_post_stop_inside_with_padding': bool(pre and post),
        }, anchor, {stamp for stamp, _ in centered}))
    return outcome


def sample_grd(scene, point):
    lon, lat = point.x, point.y
    first = utc(scene['scene_time']['Start']) - timedelta(minutes=2)
    last = utc(scene['scene_time']['End']) + timedelta(minutes=2)
    _, data = get(STAC, 48 * 1024, params={'collections': 'sentinel-1-grd', 'datetime': f'{first.isoformat()}/{last.isoformat()}',
                                           'bbox': f'{lon-.01},{lat-.01},{lon+.01},{lat+.01}', 'limit': 8})
    orbit, datatake, _ = scene['name'].removesuffix('.SAFE').split('_')[-3:]
    candidates = []
    raw_start, raw_stop = [utc(scene['scene_time'][k]) for k in ('Start', 'End')]
    for item in json.loads(data).get('features', []):
        tokens = item['id'].split('_')
        if f'_{orbit}_{datatake}' not in item['id'] or not shape(item['geometry']).covers(point):
            continue
        grd_start, grd_stop = [datetime.strptime(value, '%Y%m%dT%H%M%S').replace(tzinfo=timezone.utc) for value in tokens[-4:-2]]
        if grd_start >= raw_stop or grd_stop <= raw_start:
            continue
        midpoint = raw_start + (raw_stop - raw_start) / 2
        overlap = min(raw_stop, grd_stop) - max(raw_start, grd_start)
        candidates.append((not (grd_start <= midpoint <= grd_stop), -overlap.total_seconds(), item['id'], item))
    for midpoint_outside, neg_seconds, _, item in sorted(candidates):
        link = urlsplit(item['assets']['vh']['href'])
        if link.scheme != 's3' or link.netloc != 'sentinel-s1-l1c' or link.query:
            continue
        url = f'https://{link.netloc}.s3.eu-central-1.amazonaws.com{link.path}'
        headers, payload = get(url, 4096, headers={'Range': 'bytes=0-4095'})
        return {'grd_id': item['id'], 'bytes': len(payload), 'content_range': headers.get('Content-Range'),
                'tiff_magic': payload[:4] in (b'II*\x00', b'MM\x00*'), 'level': 'focused GRD', 'asset_url': url,
                'grd_name_time_interval_contains_raw_midpoint': not midpoint_outside,
                'nominal_raw_grd_time_interval_overlap_seconds': round(-neg_seconds, 3)}
    return {'bytes': 0, 'reason': 'No STAC product covers the onboard fix in the matching datatake'}


def known_inventory(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    records = [parse_qs(urlsplit(row['receipt']['url']).query) for row in data['queries']]
    return {
        'count': len(records),
        'spatial_bbox_hits': {voyage: sum(box(*bounds).intersects(box(*map(float, record['bbox'][0].split(','))))
                                         for record in records) for voyage, (bounds, _, _) in SCOPES.items()},
    }


def raw_8603_status(scene):
    uri = 'https://download.dataspace.copernicus.eu/odata/v1/Products'
    cmr = 'https://cmr.earthdata.nasa.gov/search/granules.json'
    name = scene['name'].removesuffix('.SAFE')
    headers = {'Range': 'bytes=0-31', 'Accept-Encoding': 'identity'}
    receipt = {'product': scene['name'], 'intended_range': headers['Range'], 'echo_bytes_received': 0}
    with requests.Session() as session:
        session.trust_env = False
        with session.get(f"{uri}({scene['id']})/$value", headers=headers, timeout=18, stream=True, allow_redirects=False) as response:
            receipt['cdse_http'] = response.status_code
            if response.status_code == 206:
                receipt['echo_bytes_received'] += len(response.raw.read(32))
        _, data = get(cmr, 48 * 1024, params={'collection_concept_id': 'C1214470561-ASF', 'producer_granule_id': name, 'page_size': 2})
        links = [link['href'] for entry in json.loads(data)['feed']['entry'] for link in entry.get('links', [])]
        zip_input = next((link for link in links if urlsplit(link).hostname == 'datapool.asf.alaska.edu' and urlsplit(link).path.endswith(name + '.zip') and not urlsplit(link).query), None)
        chain = []
        for host in ('datapool.asf.alaska.edu', 'sentinel1.asf.alaska.edu'):
            parts = urlsplit(zip_input or '')
            if parts.scheme != 'https' or parts.hostname != host or parts.query:
                break
            with session.get(zip_input, headers=headers, timeout=18, stream=True, allow_redirects=False) as response:
                chain.append([host, response.status_code])
                if response.status_code == 206:
                    receipt['echo_bytes_received'] += len(response.raw.read(32))
                    break
                zip_input = response.headers.get('Location')
        if zip_input and urlsplit(zip_input).hostname == 'urs.earthdata.nasa.gov':
            chain.append(['urs.earthdata.nasa.gov', 'login redirect'])
    receipt['asf_http_chain'] = chain
    return receipt


def local_grd_pixels(asset, position):
    product = urlsplit(asset).path.split('/')[-3]
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent / 'west_grd_novelty'))
    from raster import GRD

    limit = 3 * 1024 * 1024
    annotation = asset.replace('measurement/iw-vh.tiff', 'annotation/iw-vh.xml')
    reader = GRD(product, asset, annotation, 56, here / 'no_local_raster_cache', fetch=True, max_network_bytes=limit)
    pixel = reader.geometry.pixel(np.array([[position.y, position.x]]))[0]
    if not np.isfinite(pixel).all():
        raise ValueError('No valid GRD inverse geometry at the position')
    center_row, center_col = np.rint(pixel).astype(int)
    radius = 48
    if not (radius <= center_row < reader.height - radius and radius <= center_col < reader.width - radius):
        raise ValueError('Local window is outside the GRD image')
    rows, cols = np.meshgrid(np.arange(center_row-radius, center_row+radius+1),
                             np.arange(center_col-radius, center_col+radius+1), indexing='ij')
    tiles = (rows // reader.tile_height) * reader.tile_cols + cols // reader.tile_width
    power = np.full(rows.shape, np.nan)
    required_tiles = np.unique(tiles)
    payload_bytes = sum(reader.page.databytecounts[int(index)] for index in required_tiles)
    for index in required_tiles:
        if reader.network_bytes + payload_bytes > limit and reader.network_tiles == 0:
            break
        tile = reader.tile(int(index))
        if tile is not None:
            use = tiles == index
            power[use] = tile[rows[use] % reader.tile_height, cols[use] % reader.tile_width]
    supported = np.isfinite(power)
    y, x = np.ogrid[-radius:radius+1, -radius:radius+1]
    center = supported & (x*x + y*y <= 9)
    ring = supported & (x*x + y*y >= 12**2) & (x*x + y*y <= 32**2)
    return {'budget': limit, 'bytes': reader.network_bytes, 'tiles_read': reader.network_tiles,
            'planned_tiles': len(required_tiles), 'planned_tile_bytes': payload_bytes,
            'window_width_pixels': power.shape[1], 'finite_pixels': int(supported.sum()),
            'center_radius3_finite_pixels': int(center.sum()), 'ring_radius12_to32_finite_pixels': int(ring.sum()),
            'center_radius3_max_dn_squared_db': round(float(np.max(power[center])), 3) if center.any() else None,
            'ring_radius12_to32_median_dn_squared_db': round(float(np.median(power[ring])), 3) if ring.any() else None,
            'reference': 'Linear interpolation between the two onboard GPS fixes bracketing the SLC catalogue interval',
            'local_target_detection_or_association_scored': False}


def sample_burst(scene, point, track, shortlist, grd):
    area = point.buffer(.004).envelope.wkt
    raw_start = utc(scene['scene_time']['Start'])
    raw_stop = utc(scene['scene_time']['End'])
    datatake = int(scene['name'].removesuffix('.SAFE').split('_')[-2], 16)
    filters = [f'DatatakeID eq {datatake}', "PolarisationChannels eq 'VH'",
               f"ContentDate/Start ge {(raw_start - timedelta(seconds=10)).isoformat()}",
               f"ContentDate/Start le {(raw_stop + timedelta(seconds=35)).isoformat()}",
               f"OData.CSC.Intersects(area=geography'SRID=4326;{area}')"]
    _, data = get(CDSE.removesuffix('Products') + 'Bursts', 48 * 1024,
                  params={'$filter': ' and '.join(filters), '$top': 15, '$orderby': 'ContentDate/Start asc'})
    results = []
    for item in json.loads(data)['value']:
        geom = shape(item['GeoFootprint'])
        if not geom.covers(point):
            continue
        before, after = [utc(item['ContentDate'][k]) for k in ('Start', 'End')]
        available = [(stamp, pt) for stamp, pt in track if geom.covers(pt)]
        pre = [stamp for stamp, _ in available if stamp <= before]
        post = [stamp for stamp, _ in available if stamp >= after]
        gps_pre, gps_post = max(pre, default=None), min(post, default=None)
        raw_interval_matches = [candidate['name'] for candidate, _ in shortlist
                                if candidate['name'].split('_')[-2] == scene['name'].split('_')[-2]
                                and before <= utc(candidate['scene_time']['End'])
                                and after >= utc(candidate['scene_time']['Start'])]
        results.append({
            'name': item['Name'], 'id': item['Id'], 'parent_slc_product': item['ParentProductName'],
            'swath': item['SwathIdentifier'], 'catalogue_content_date': item['ContentDate'],
            'catalogue_azimuth_time': item['AzimuthTime'],
            'catalogue_interval_intersects_selected_raw_nominal_interval': before <= raw_stop and after >= raw_start,
            'same_datatake_shortlisted_raw_nominal_intervals_covering_burst': raw_interval_matches,
            'closest_pre_gps_utc': gps_pre.astimezone(timezone.utc).isoformat().replace('+00:00', 'Z') if gps_pre else None,
            'closest_post_gps_utc': gps_post.astimezone(timezone.utc).isoformat().replace('+00:00', 'Z') if gps_post else None,
            'gps_fixes_in_burst_catalogue_interval': sum(before <= stamp <= after for stamp, _ in available),
        })
        if gps_pre and gps_post and gps_post > gps_pre and grd and grd.get('asset_url') and 'local_grd_pixels' not in grd:
            points_by_time = dict(available)
            alpha = ((before + (after-before)/2) - gps_pre) / (gps_post-gps_pre)
            left, right = points_by_time[gps_pre], points_by_time[gps_post]
            position = Point(left.x + alpha * (right.x-left.x), left.y + alpha * (right.y-left.y))
            try:
                grd['local_grd_pixels'] = local_grd_pixels(grd['asset_url'], position)
            except (OSError, ValueError, KeyError, ImportError) as error:
                grd['local_grd_pixels'] = {'error_type': type(error).__name__, 'verified': False}
    return {'metadata_response_bytes': len(data), 'matched_bursts': results, 'burst_payload_bytes': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('receipt.json'))
    parser.add_argument('--anonymous-roster', type=Path, default=Path(__file__).resolve().parent.parent / 'rfinject_full_optical_catalogue_join' / 'earth_search.json')
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=5) as group:
        first = group.submit(catalogue, V06)
        second = group.submit(catalogue, T01)
        third = group.submit(read_track, T01, 14000)
        direct_5a44 = group.submit(read_track, V06, 60, (utc('2025-10-27T19:32:00Z'), utc('2025-10-27T19:36:00Z')))
        v06_scenes, v06_catalogue_bytes = first.result()
        t01_scenes, t01_catalogue_bytes = second.result()
        t01_fixes, t01_bytes = third.result()
        local, local_bytes = direct_5a44.result()
        windows = merged_windows(v06_scenes)
        planned_bytes = 1400 * 1024 + (1 + len(windows)) * 24 * 1024
        if planned_bytes > TOTAL_GPS_LIMIT:
            raise ValueError('The WFS batch cannot fit the fixed budget')
        reads = list(group.map(lambda window: read_track(V06, 300, window), windows))
    fixes = {stamp: point for series, _ in reads for stamp, point in series}
    data = {}
    for voyage, (scenes, track, metadata_bytes, track_bytes) in {
        V06: (v06_scenes, sorted(fixes.items()), v06_catalogue_bytes, sum(size for _, size in reads)),
        T01: (t01_scenes, t01_fixes, t01_catalogue_bytes, t01_bytes),
    }.items():
        cases = measure(scenes, track)
        shortlist = [(scene, anchor) for scene, anchor, _ in cases if anchor is not None]
        gaps = Counter(int((b[0]-a[0]).total_seconds()) for a,b in zip(track,track[1:]) if 0 < (b[0]-a[0]).total_seconds() <= 120)
        same_grd = None
        if shortlist:
            try:
                same_grd = sample_grd(shortlist[0][0], shortlist[0][1][1])
            except (requests.RequestException, ValueError, KeyError) as error:
                same_grd = {'bytes': 0, 'error_type': type(error).__name__}
        burst = sample_burst(shortlist[0][0], shortlist[0][1][1], track, shortlist, same_grd) if voyage == V06 and shortlist else None
        data[voyage] = {'catalogue_bytes': metadata_bytes, 'wfs_csv_bytes': track_bytes, 'nominal_iw_mothers': len(cases),
                        'gps_fix_rows': len(track), 'adjacent_gap_counts_through_120s': dict(gaps),
                        'observed_gps_fixes_within_nominal_scene_interval_and_footprint': sum(len(stamps) for _, _, stamps in cases),
                        'distinct_gps_timestamps_inside_at_least_one_scene': len(set().union(*(stamps for _, _, stamps in cases))),
                        'distinct_datatakes_with_nominal_candidate': len({scene['name'].removesuffix('.SAFE').split('_')[-2] for scene, _ in shortlist}),
                        'nominal_candidates_with_gps_fix_within_60s_padding': [scene for scene,_ in shortlist],
                        'range_probe_focused_image_for_earliest_candidate': same_grd,
                        'local_official_vh_slc_burst_catalogue_for_earliest_candidate': burst}
    bass = box(141.49, -41.325, 149.327, -37.759)
    nominated = next(scene for scene in data[V06]['nominal_candidates_with_gps_fix_within_60s_padding']
                     if scene['name'].endswith('_8603.SAFE'))
    raw_access = raw_8603_status(nominated)
    output = {'voyage_scopes': SCOPES, 'data': data, 'v06_query_time_windows': len(windows), 'wfs_byte_budget': TOTAL_GPS_LIMIT,
              'known_anonymous_raw_inventory': known_inventory(args.anonymous_roster),
              'direct_v06_clock_during_5a44': {'wfs_csv_bytes': local_bytes, 'gps_fix_rows': len(local),
                                               'rows_in_bass_strait_nominal_scope': sum(bass.covers(point) for _,point in local)},
              '8603_anonymous_raw_probe': raw_access, 'new_anonymous_raw_bytes': raw_access['echo_bytes_received'],
              'admitted_native_rd_scene_count': 0, 'admitted_area_km2': 0}
    args.output.write_text(json.dumps(output, sort_keys=True, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
