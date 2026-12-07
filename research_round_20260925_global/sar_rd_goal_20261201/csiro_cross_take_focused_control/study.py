"""Compare focused VH response around independently timed own-ship GPS on two dates."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

import numpy as np
from shapely.geometry import MultiPoint, Point, shape


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'csiro_public_ownship_iw_admission'))
from probe import CDSE, STAC, V06, get, read_track, utc

sys.path.insert(0, str(HERE.parent / 'west_grd_novelty'))
from raster import GRD


TAKES = ('07B66B', '07BA62')
METADATA_LIMIT = 64 * 1024
GRD_LIMIT = 4 * 1024 * 1024
WINDOW_RADIUS = 48
PATCH_RADIUS_SQUARED = 9
PATCH_RADII = (16, 30)
DIRECTIONS = 8


def raw_time(product):
    return tuple(utc(product['scene_time'][key]) for key in ('Start', 'End'))


def timing_pair(track, polygon, before, after):
    follows = [(stamp, point) for stamp, point in track if stamp >= after and polygon.covers(point)]
    precedes = [(stamp, point) for stamp, point in track if stamp <= before and polygon.covers(point)]
    if not follows or not precedes:
        return None
    return precedes[-1], follows[0]


def interpolate(pair, stamp):
    (low, a), (high, b) = pair
    if not low <= stamp <= high or low == high:
        return None
    alpha = (stamp - low) / (high-low)
    return Point(a.x + alpha * (b.x-a.x), a.y + alpha * (b.y-a.y))


def track_bursts(take, mothers):
    early = min(raw_time(m)[0] for m in mothers)
    late = max(raw_time(m)[1] for m in mothers)
    track, wfs_bytes = read_track(V06, 100, (early-timedelta(seconds=45), late+timedelta(seconds=45)))
    area = MultiPoint([point for _, point in track]).buffer(.004).envelope.wkt
    filters = [f'DatatakeID eq {int(take, 16)}', "PolarisationChannels eq 'VH'",
               f"ContentDate/Start ge {(early-timedelta(seconds=20)).isoformat()}",
               f"ContentDate/Start le {(late+timedelta(seconds=20)).isoformat()}",
               f"OData.CSC.Intersects(area=geography'SRID=4326;{area}')"]
    _, data = get(CDSE.removesuffix('Products') + 'Bursts', METADATA_LIMIT,
                  params={'$filter': ' and '.join(filters), '$top': 16, '$orderby': 'ContentDate/Start asc'})
    result = json.loads(data)
    if any(key.lower().endswith('nextlink') for key in result):
        raise ValueError('The burst metadata query requires pagination')
    eligible = []
    evidence = []
    for burst in result['value']:
        start, stop = [utc(burst['ContentDate'][key]) for key in ('Start', 'End')]
        azimuth = utc(burst['AzimuthTime'])
        middle = start + (stop-start)/2
        overlapping = [p['name'][-9:-5] for p in mothers if raw_time(p)[0] <= start and stop <= raw_time(p)[1]]
        geometry = shape(burst['GeoFootprint'])
        pair = timing_pair(track, geometry, start, stop)
        intersects = [stamp for stamp, point in track if start <= stamp <= stop and geometry.covers(point)]
        out = {'id': burst['Id'], 'name': burst['Name'], 'parent_slc': burst['ParentProductName'],
               'catalogue_interval_utc': burst['ContentDate'], 'catalogue_midpoint_utc': middle.isoformat(),
               'azimuth_time_utc': burst['AzimuthTime'], 'containing_raw_catalogue_mothers': overlapping,
               'direct_fix_count_inside_catalogue_interval': len(intersects)}
        evidence.append(out)
        if not pair or not overlapping:
            continue
        span = (pair[1][0]-pair[0][0]).total_seconds()
        position = interpolate(pair, middle)
        out['bracketing_fixes_utc'] = [t.isoformat() for t, _ in pair]
        out['bracketing_span_seconds'] = span
        if position is not None and geometry.covers(position):
            az_pair = timing_pair(track, geometry, azimuth, azimuth)
            az_position = interpolate(az_pair, azimuth) if az_pair else None
            eligible.append((span, start, burst['Id'], position, az_position, out))
    choice = min(eligible, default=None)
    source = {'wfs_csv_fixes': len(track), 'wfs_csv_bytes': wfs_bytes, 'burst_metadata_bytes': len(data),
              'matched_burst_catalogue': evidence}
    return choice, source


def grd_asset(take, point, burst):
    t0 = utc(burst['catalogue_interval_utc']['Start'])
    t1 = utc(burst['catalogue_interval_utc']['End'])
    local = point.buffer(.01).envelope.bounds
    _, data = get(STAC, METADATA_LIMIT, params={
        'collections': 'sentinel-1-grd', 'limit': 16, 'bbox': ','.join(map(str, local)),
        'datetime': f'{(t0-timedelta(minutes=2)).isoformat()}/{(t1+timedelta(minutes=2)).isoformat()}',
    })
    available = []
    for item in json.loads(data)['features']:
        if not item['id'].endswith('_'+take) or not shape(item['geometry']).covers(point):
            continue
        filename_start, filename_stop = [datetime.strptime(value, '%Y%m%dT%H%M%S').replace(tzinfo=timezone.utc)
                                         for value in item['id'].split('_')[-4:-2]]
        if not (filename_start <= t0 <= t1 <= filename_stop):
            continue
        link = urlsplit(item['assets']['vh']['href'])
        if link.scheme != 's3' or link.netloc != 'sentinel-s1-l1c' or link.query:
            continue
        midpoint_difference = abs(((t0+(t1-t0)/2)-(filename_start+(filename_stop-filename_start)/2)).total_seconds())
        available.append((midpoint_difference, item['id'], link.path))
    if not available:
        return None, len(data)
    _, name, path = min(available)
    return {'public_grd_product': name, 'asset_url': 'https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com'+path}, len(data)


def patch_scores(power):
    radius = WINDOW_RADIUS
    u, v = np.ogrid[-radius:radius+1, -radius:radius+1]
    centers = [(0, 0)]
    for distance in PATCH_RADII:
        for angle in np.arange(DIRECTIONS) * 2*np.pi/DIRECTIONS:
            centers.append((round(distance*np.sin(angle)), round(distance*np.cos(angle))))
    peaks = []
    valid_counts = []
    all_patches = []
    for y, x in centers:
        region = (u-y)**2+(v-x)**2 <= PATCH_RADIUS_SQUARED
        if any(np.any(region & prev) for prev in all_patches):
            raise ValueError('Fixed control disks overlap')
        all_patches.append(region)
        values = power[region]
        valid = np.isfinite(values)
        valid_counts.append(int(valid.sum()))
        peaks.append(float(values.max()) if valid.all() else None)
    center, controls = peaks[0], [peak for peak in peaks[1:] if peak is not None]
    return {'window_valid_pixels': int(np.isfinite(power).sum()), 'centred_valid_pixels': valid_counts[0],
            'supported_equal_area_controls': len(controls), 'control_valid_pixel_count_each': valid_counts[1:],
            'center_peak_dn_squared_db': round(center, 3) if center is not None else None,
            'control_peaks_dn_squared_db': [round(peak, 3) if peak is not None else None for peak in peaks[1:]],
            'controls_equal_or_above_center': int(sum(peak >= center for peak in controls)) if center is not None else None,
            'center_minus_control_median_db': round(center-float(np.median(controls)), 3) if center is not None and controls else None,
            'center_minus_largest_control_db': round(center-max(controls), 3) if center is not None and controls else None}


def read_grd(grd, position, alternative):
    asset = grd['asset_url']
    product = urlsplit(asset).path.split('/')[-3]
    annotation = asset.replace('measurement/iw-vh.tiff', 'annotation/iw-vh.xml')
    reader = GRD(product, asset, annotation, 56, HERE / 'no_local_raster_cache', fetch=True, max_network_bytes=GRD_LIMIT)
    points = [position] if alternative is None else [position, alternative]
    locations = reader.geometry.pixel(np.array([[p.y, p.x] for p in points]))
    if not np.isfinite(locations[0]).all():
        raise ValueError('The interpolated GPS centre has no valid image location')
    radius = WINDOW_RADIUS
    windows = []
    indices = set()
    for line in locations:
        if not np.isfinite(line).all():
            windows.append(None)
            continue
        y, x = np.rint(line).astype(int)
        if not (radius <= y < reader.height-radius and radius <= x < reader.width-radius):
            windows.append(None)
            continue
        rr, cc = np.meshgrid(np.arange(y-radius, y+radius+1), np.arange(x-radius, x+radius+1), indexing='ij')
        tiles = (rr // reader.tile_height)*reader.tile_cols+cc // reader.tile_width
        indices.update(np.unique(tiles))
        windows.append((rr, cc, tiles))
    budget_before = reader.network_bytes
    declared = sum(reader.page.databytecounts[int(i)] for i in indices)
    cache = {i: reader.tile(int(i)) for i in sorted(indices)} if budget_before+declared <= GRD_LIMIT else {}
    summaries = []
    for window in windows:
        if window is None:
            summaries.append(None)
            continue
        rr, cc, indices_at_points = window
        power = np.full(rr.shape, np.nan)
        y, x = rr % reader.tile_height, cc % reader.tile_width
        clean = (y > 0) & (x > 0) & (y < reader.tile_height-1) & (x < reader.tile_width-1)
        for index, tile in cache.items():
            if tile is not None:
                keep = (indices_at_points == index) & clean
                power[keep] = tile[y[keep], x[keep]]
        summaries.append(patch_scores(power))
    return {'metadata_network_bytes': budget_before, 'planned_tile_bytes': declared, 'planned_tiles': len(indices),
            'actual_network_bytes': reader.network_bytes, 'tiles_read': reader.network_tiles,
            'center_displacement_between_clock_choices_pixels': round(float(np.linalg.norm(locations[1]-locations[0])), 4)
            if len(locations) == 2 and np.isfinite(locations[1]).all() else None,
            'catalogue_interval_midpoint_control': summaries[0],
            'azimuth_time_control_sensitivity': summaries[1] if len(summaries) == 2 else None}


def one_take(take, roster):
    mothers = [scene for scene in roster if scene['name'].split('_')[-2] == take]
    choice, metadata = track_bursts(take, mothers)
    if choice is None:
        return metadata | {'measurement_status': 'No qualifying locally bracketed burst'}
    _, _, _, location, az_location, burst = choice
    grd, stac_bytes = grd_asset(take, location, burst)
    if grd is None:
        return metadata | {'selected_burst': burst, 'stac_bytes': stac_bytes, 'measurement_status': 'No same-take locally overlapping GRD'}
    try:
        pixels = read_grd(grd, location, az_location)
    except (OSError, ValueError, KeyError, ImportError) as error:
        pixels = {'error': type(error).__name__}
    return metadata | {'selected_burst': burst, 'stac_bytes': stac_bytes, 'grd': grd | pixels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'receipt.json')
    parser.add_argument('--roster', type=Path, default=HERE.parent / 'csiro_public_ownship_iw_admission' / 'receipt.json')
    args = parser.parse_args()
    roster = json.loads(args.roster.read_text())['data'][V06]['nominal_candidates_with_gps_fix_within_60s_padding']
    with ThreadPoolExecutor(max_workers=2) as pool:
        takes = dict(zip(TAKES, pool.map(lambda take: one_take(take, roster), TAKES), strict=True))
    receipt = {'takes': takes, 'raw_archive_requests': 0, 'native_raw_bytes': 0, 'ships_represented': 1,
               'admitted_native_rd_scenes': 0, 'admitted_area_km2': 0, 'grd_byte_ceiling_per_take': GRD_LIMIT,
               'rule': 'shortest onboard GPS bracket, then earliest SLC metadata start; no measurement-based selection',
               'control_rule': 'maximum 3x3-averaged DN-squared dB in the centre radius-3 disk and 16 equal non-overlapping disks centered in two rings of radius 16 and 30 pixels; no independent empty-water adjudication'}
    args.output.write_text(json.dumps(receipt, allow_nan=False, sort_keys=True, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
