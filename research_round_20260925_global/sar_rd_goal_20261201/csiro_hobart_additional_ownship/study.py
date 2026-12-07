"""Audit independent Hobart voyage records and an adjacent GRD footprint without storing vessel positions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

import requests
from shapely.geometry import MultiPoint, Point, shape


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'csiro_cross_take_focused_control'))
from study import grd_asset, interpolate, read_grd

sys.path.insert(0, str(HERE.parent / 'csiro_public_ownship_iw_admission'))
from probe import CDSE, SCOPES, STAC, V06, WFS, catalogue, get, measure, merged_windows, read_track, utc


VOYAGES = {
    'IN2025_E01': ((145.3, -44.3, 149.0, -42.1), '2025-02-18', '2025-03-02'),
    'IN2025_V04': ((146.4, -43.4, 148.3, -42.0), '2025-05-26', '2025-06-28'),
}
GPS_LIMIT_PER_WINDOW = 24 * 1024


def read_voyage_fixes(voyage, start, stop):
    low, high = [time.strftime('%Y-%m-%d %H:%M:%S') for time in (start, stop)]
    headers, data = get(WFS, GPS_LIMIT_PER_WINDOW, params={
        'service': 'WFS', 'version': '1.0.0', 'request': 'GetFeature', 'typeName': f'mnf:{voyage}_VOYAGE',
        'outputFormat': 'CSV', 'maxFeatures': 300,
        'propertyName': 'DATE_TIME_UTC,LATITUDE_DEGNORTH,LONGITUDE_DEGEAST,GPS_QC',
        'sortBy': 'DATE_TIME_UTC A', 'CQL_FILTER': f"DATE_TIME_UTC BETWEEN '{low}' AND '{high}'",
    })
    if 'text/csv' not in headers.get('Content-Type', ''):
        raise ValueError('Expected public CSV track points')
    rows = list(csv.DictReader(io.StringIO(data.decode('utf-8'))))
    if len(rows) >= 300:
        raise ValueError('Reached the fixed request row limit')
    fixes = [(utc(r['DATE_TIME_UTC']), Point(float(r['LONGITUDE_DEGEAST']), float(r['LATITUDE_DEGNORTH'])))
             for r in rows if r['GPS_QC'] == '0' and r['LATITUDE_DEGNORTH'] and r['LONGITUDE_DEGEAST']]
    return fixes, len(data)


def audit_voyage(voyage):
    SCOPES[voyage] = VOYAGES[voyage]
    items, catalogue_bytes = catalogue(voyage)
    windows = merged_windows(items)
    if len(windows) * GPS_LIMIT_PER_WINDOW > 512 * 1024:
        raise ValueError('Voyage is too large for the fixed clock-only request budget')
    position = {}
    wfs_bytes = 0
    for first, last in windows:
        fixes, size = read_voyage_fixes(voyage, first, last)
        position.update(fixes)
        wfs_bytes += size
    track = sorted(position.items())
    candidates = [item for item, anchor, _ in measure(items, track) if anchor is not None]
    receipt = {'public_catalogue_mother_count': len(items), 'catalogue_bytes': catalogue_bytes,
               'gps_short_windows': len(windows), 'unique_gps_fixes': len(track),
               'gps_csv_bytes': wfs_bytes, 'nominal_scene_candidates': candidates}
    return receipt, track


def local_burst(scene, track):
    low, high = [utc(scene['scene_time'][name]) for name in ('Start', 'End')]
    local = [(t, p) for t, p in track if low-timedelta(seconds=45) <= t <= high+timedelta(seconds=45)]
    area = MultiPoint([p for _, p in local]).buffer(.004).envelope.wkt
    take = scene['name'].split('_')[-2]
    _, data = get(CDSE.removesuffix('Products')+'Bursts', 48 * 1024, params={
        '$filter': f"DatatakeID eq {int(take, 16)} and PolarisationChannels eq 'VH' and "
                   f"ContentDate/Start ge {low.isoformat()} and ContentDate/Start le {high.isoformat()} and "
                   f"OData.CSC.Intersects(area=geography'SRID=4326;{area}')", '$orderby': 'ContentDate/Start asc', '$top': 12,
    })
    candidates = []
    for item in json.loads(data)['value']:
        start, stop = [utc(item['ContentDate'][k]) for k in ('Start', 'End')]
        if not low <= start <= stop <= high:
            continue
        geometry = shape(item['GeoFootprint'])
        pre = [(t, p) for t, p in local if t <= start and geometry.covers(p)]
        post = [(t, p) for t, p in local if t >= stop and geometry.covers(p)]
        if not pre or not post:
            continue
        pair = pre[-1], post[0]
        middle = start+(stop-start)/2
        point = interpolate(pair, middle)
        if point is None or not geometry.covers(point):
            continue
        span = (pair[1][0]-pair[0][0]).total_seconds()
        burst = {'id': item['Id'], 'name': item['Name'], 'catalogue_interval_utc': item['ContentDate'],
                 'azimuth_time_utc': item['AzimuthTime'], 'bracketing_gps_fixes_utc': [p[0].isoformat() for p in pair],
                 'span_seconds': span, 'matched_raw_mother': scene['name'], 'burst_metadata_bytes': len(data)}
        candidates.append((span, start, item['Id'], burst, point, interpolate(pair, utc(item['AzimuthTime']))))
    if not candidates:
        return {'matched': False}
    _, _, _, burst, point, azimuth = min(candidates)
    asset, size = grd_asset(take, point, burst)
    if asset is None:
        return burst | {'grd_stac_bytes': size, 'grd': None}
    return burst | {'grd_stac_bytes': size, 'grd': asset | read_grd(asset, point, azimuth)}


def exact_raw(scene):
    name = scene['name'].removesuffix('.SAFE')
    _, data = get('https://cmr.earthdata.nasa.gov/search/granules.json', 24 * 1024,
                  params={'collection_concept_id': 'C1214470561-ASF', 'producer_granule_id': name, 'page_size': 2})
    entries = json.loads(data)['feed']['entry']
    links = (link['href'] for item in entries for link in item.get('links', []))
    asf = next((link for link in links if urlsplit(link).hostname == 'datapool.asf.alaska.edu'
                and urlsplit(link).path.endswith('/'+name+'.zip') and not urlsplit(link).query), None)
    cdse = f"https://download.dataspace.copernicus.eu/odata/v1/Products({scene['id']})/$value"
    archive_bytes = 0
    headers = {'Range': 'bytes=0-31', 'Accept-Encoding': 'identity'}
    chain = []
    with requests.Session() as session:
        session.trust_env = False
        with session.get(cdse, headers=headers, stream=True, allow_redirects=False, timeout=18) as resp:
            cdse_status = resp.status_code
            if resp.status_code == 206:
                archive_bytes += len(resp.raw.read(32))
        for host in ('datapool.asf.alaska.edu', 'sentinel1.asf.alaska.edu'):
            parts = urlsplit(asf or '')
            if parts.scheme != 'https' or parts.hostname != host or parts.query:
                break
            with session.get(asf, headers=headers, stream=True, allow_redirects=False, timeout=18) as resp:
                chain.append([host, resp.status_code])
                if resp.status_code == 206:
                    archive_bytes += len(resp.raw.read(32))
                    break
                asf = resp.headers.get('Location')
    if urlsplit(asf or '').hostname == 'urs.earthdata.nasa.gov':
        chain.append(['urs.earthdata.nasa.gov', 'login redirect'])
    return {'candidate': scene['name'], 'cmr_hits': len(entries), 'cdse_status': cdse_status,
            'asf_chain': chain, 'raw_archive_body_bytes': archive_bytes, 'range_requested': headers['Range']}


def november_control():
    start, stop = map(utc, ('2025-11-10T19:12:42.761754Z', '2025-11-10T19:12:43.658055Z'))
    track, size = read_track(V06, 10, (utc('2025-11-10T19:12:38Z'), utc('2025-11-10T19:12:46Z')))
    point = interpolate((track[0], track[-1]), start+(stop-start)/2)
    if point is None:
        raise ValueError('Expected the two previously confirmed November 10 fixes')
    _, data = get(STAC, 48 * 1024, params={'collections': 'sentinel-1-grd', 'limit': 12,
                  'bbox': ','.join(map(str, point.buffer(.12).envelope.bounds)),
                  'datetime': '2025-11-10T19:09:00Z/2025-11-10T19:16:00Z'})
    status = []
    for feature in json.loads(data)['features']:
        name = feature['id']
        if not name.endswith('_07BA62'):
            continue
        t0, t1 = [datetime.strptime(value, '%Y%m%dT%H%M%S').replace(tzinfo=timezone.utc)
                  for value in name.split('_')[-4:-2]]
        status.append({'grd_name': name, 'covers_interpolated_position': shape(feature['geometry']).covers(point),
                       'covers_burst_catalogue_time_interval': t0 <= start and stop <= t1})
    return {'same_timed_ship_observation': True, 'gps_csv_bytes': size, 'grd_catalogue_bytes': len(data),
            'grd_candidates': status, 'new_image_science_bytes': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE/'receipt.json')
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=3) as pool:
        novelty = pool.submit(november_control)
        analyses = dict(zip(VOYAGES, pool.map(audit_voyage, VOYAGES), strict=True))
        e01, track = analyses['IN2025_E01']
        accepted = next(item for item in e01['nominal_scene_candidates'] if item['name'].endswith('_BB9E.SAFE'))
        raw = pool.submit(exact_raw, accepted)
        burst = pool.submit(local_burst, accepted, track)
        out = {'voyage_query_scopes': VOYAGES, 'voyages': {voyage: pair[0] for voyage, pair in analyses.items()},
               'november_second_grd_nominal_control': novelty.result(), 'new_bb9e_raw_access': raw.result(),
               'new_bb9e_burst_and_focused': burst.result(), 'admitted_native_rd_scenes': 0, 'admitted_area_km2': 0}
    args.output.write_text(json.dumps(out, indent=2, sort_keys=True, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
