"""Read calibrated public Sentinel-1 GRD samples at independently dated fixed controls."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from itertools import product
from math import cos, radians
from pathlib import Path
import json
import warnings
import xml.etree.ElementTree as ET
import zlib

import numpy as np
import requests
from shapely.geometry import Point, Polygon
import tifffile

from height_regression import source_module

HERE = Path(__file__).resolve().parent
BEFORE = HERE.parent / 'norway_2bcb_hovden_fixed_aids' / 'receipt.json'
TERRAIN = 'https://ws.geonorge.no/hoydedata/v1/punkt'
FOCUS_CAP = 24 * 1024**2
LAND = {'Skog', 'AapentOmraade', 'ÅpentOmråde', 'DyrketMark', 'Myr'}
RAY = np.array([(x, y) for x, y in product((-1, 0, 1), repeat=2) if x or y], dtype=float)
RAY /= np.linalg.norm(RAY, axis=1, keepdims=True)
CORNERS = list(product((-26, 26), repeat=2))


def metres_per_degree(loc):
    return np.array([111195 * cos(radians(loc[1])), 111195])


def shifted(loc, meters):
    return tuple(loc + np.asarray(meters) / metres_per_degree(loc))


def local_gap(a, b):
    return np.linalg.norm((np.array(a) - b) * metres_per_degree(a))


def surface(sample):
    height = sample.get('z')
    if height is None:
        return None
    if sample['datakilde'] == 'dtm1' and sample['terreng'] in LAND and height >= 2:
        return 'land'
    if sample['terreng'] == 'Havflate' and height <= -5:
        return 'water'
    return None


def terrain(api_read, locations):
    all_rows = []
    requests = []
    for start in range(0, len(locations), 36):
        points = np.array(locations[start:start + 36]).round(8).tolist()
        reply, receipt = api_read(TERRAIN, 120000, params={
            'koordsys': 4326, 'punkter': json.dumps(points, separators=(',', ':')),
        })
        doc = json.loads(reply)
        assert doc['koordsys'] == 4326 and len(doc['punkter']) == len(points)
        assert np.max(np.abs(np.array(points) - np.array([(p['x'], p['y']) for p in doc['punkter']]))) < 1e-7
        all_rows.extend(doc['punkter'])
        # Public query coordinates need not be duplicated in the results.
        requests.append({k: v for k, v in receipt.items() if k != 'public_source'} | {'samples': len(points)})
    return all_rows, requests


def nearest_hovden(loc, api, geoid):
    offsets = [(e, n) for e, n in product(range(-875, 876, 175), repeat=2)
               if 175 <= np.hypot(e, n) <= 875]
    offsets.sort(key=lambda point: (np.hypot(*point), point))
    centres = [shifted(loc, offset) for offset in offsets]
    terrain_rows, receipts = terrain(api, centres)
    viable = [(p, row) for p, row in zip(centres, terrain_rows) if surface(row)]
    corners, corner_receipts = terrain(api, [shifted(p, off) for p, _ in viable for off in CORNERS])
    controls = {'land': [], 'water': []}
    for i, (centre, row) in enumerate(viable):
        kind = surface(row)
        chunk = [row, *corners[4*i:4*i+4]]
        assert len(chunk) == 5
        if all(surface(val) == kind for val in chunk) and (kind == 'water' or np.ptp([val['z'] for val in chunk]) <= 8):
            h = geoid + (row['z'] if kind == 'land' else 0)
            controls[kind].append((centre, h))
    assert all(len(branch) >= 4 for branch in controls.values()), {k: len(v) for k, v in controls.items()}
    return {kind: vals[:4] for kind, vals in controls.items()}, {
        'centres': len(centres), 'classified_centre_counts': dict(Counter(surface(r) or 'other' for r in terrain_rows)),
        'qualified_with_corners': {k: len(v) for k, v in controls.items()},
        'used_control_centres_elevation_m': {k: [float(h) for _, h in v[:4]] for k, v in controls.items()},
        'source': TERRAIN, 'receipts': receipts + corner_receipts,
    }


def farm_controls(towers, api, geoid, polygon):
    centres, receipts = terrain(api, towers)
    assert all(r['datakilde'] == 'dtm1' and 0 < r['z'] < 650 for r in centres)
    support = []
    for index, site in enumerate(towers):
        for point in [shifted(site, ray * 160) for ray in RAY]:
            if polygon.covers(Point(point)) and min(local_gap(point, t) for t in towers) >= 75:
                support.append((index, point))
    rows, more = terrain(api, [site for _, site in support])
    by_turbine = [[] for _ in towers]
    for (index, loc), row in zip(support, rows):
        base = centres[index]['z']
        if surface(row) == 'land' and abs(row['z'] - base) <= 15:
            by_turbine[index].append((loc, geoid + row['z']))
    return [(loc, geoid + row['z']) for loc, row in zip(towers, centres)], by_turbine, {
        'requested_candidates': len(support), 'qualified_towers': sum(len(x) >= 4 for x in by_turbine),
        'qualified_controls_per_turbine': [len(x) for x in by_turbine],
        'surface_classes_centres': dict(Counter(r['terreng'] for r in centres)),
        'tower_land_terrain_elevation_m_range': [min(r['z'] for r in centres), max(r['z'] for r in centres)],
        'receipts': receipts + more,
    }


class GRDImage:
    def __init__(self, old, pol, cap):
        self.url = old['GRD'] + f'measurement/iw-{pol}.tiff'
        self.receive = old['exact_range']
        prefix, self.prefix = self.receive(self.url, 0, 131072)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            with tifffile.TiffFile(BytesIO(prefix)) as tiff:
                page = tiff.pages[0]
                assert page.is_tiled and page.dtype == np.dtype('uint16') and int(page.compression) == 8
                assert int(page.predictor) == 1 and tiff.byteorder == '<'
                self.height, self.width = page.shape
                self.dy, self.dx = page.tilelength, page.tilewidth
                self.offsets = page.dataoffsets
                self.sizes = page.databytecounts
        self.tiles = {}
        self.receipts = []
        self.maximum_bytes = cap
        root_data, self.lut_receipt = old['BASE']['read'](old['GRD'] + f'annotation/calibration/calibration-iw-{pol}.xml', 1_200_000)
        root = ET.fromstring(root_data)
        assert root.findtext('./adsHeader/polarisation') == pol.upper()
        self.curves = [(int(row.findtext('line')), np.fromstring(row.findtext('pixel'), sep=' '),
                        np.fromstring(row.findtext('sigmaNought'), sep=' '))
                       for row in root.findall('.//calibrationVector')]
        self.lines = np.array([t[0] for t in self.curves])
        assert np.all(np.diff(self.lines) > 0)

    @property
    def bytes(self):
        return self.prefix['bytes'] + sum(x['bytes'] for x in self.receipts)

    def tile(self, row, col):
        index = row * ((self.width+self.dx-1)//self.dx) + col
        if index not in self.tiles:
            size = self.sizes[index]
            if self.bytes + size > self.maximum_bytes:
                raise ValueError('Focus tile plan exceeded the preregistered TIFF budget')
            compressed, receipt = self.receive(self.url, int(self.offsets[index]), int(size))
            values = np.frombuffer(zlib.decompress(compressed), dtype='<u2')
            self.tiles[index] = values.reshape(self.dy, self.dx)
            self.receipts.append(receipt | {'tile_index': int(index)})
        return self.tiles[index]

    def sigma_lut(self, x, y):
        i = np.minimum(np.maximum(np.searchsorted(self.lines, y), 1), len(self.lines)-1)
        lower, upper = self.curves[i-1], self.curves[i]
        frac = (y-lower[0])/(upper[0]-lower[0])
        return ((1-frac)*np.interp(x, lower[1], lower[2]) + frac*np.interp(x, upper[1], upper[2]))

    def cutout(self, xy, half):
        cx, cy = map(lambda value: int(round(value)), xy)
        rows = range(cy-half, cy+half+1)
        cols = np.arange(cx-half, cx+half+1)
        assert 0 <= rows.start < rows.stop <= self.height and cols[0] >= 0 and cols[-1] < self.width
        dn = np.array([[self.tile(y//self.dy, x//self.dx)[y%self.dy, x%self.dx] for x in cols] for y in rows])
        lut = np.array([self.sigma_lut(cols, y) for y in rows])
        assert np.all(dn > 0) and np.all(lut > 0)
        return (dn.astype(float) / lut)**2

    def receipt(self):
        return {'tiff_prefix': self.prefix, 'tiff_tiles': self.receipts, 'tiff_bytes': self.bytes,
                'lut': self.lut_receipt, 'image_rows_columns': [self.height, self.width],
                'tile_rows_columns': [self.dy, self.dx]}


def db(power):
    assert np.isfinite(power) and power > 0
    return float(10*np.log10(power))


def window_stats(image, xy):
    cut = image.cutout(xy, 1)
    return np.max(cut), np.median(cut)


def local(a, refs):
    return {'peak_sigma0_db': db(a[0]), 'median_sigma0_db': db(a[1]),
            'n_controls': len(refs), 'peak_vs_median_control_peak_db': db(a[0]/np.median([r[0] for r in refs])),
            'peak_vs_maximum_control_peak_db': db(a[0]/max(r[0] for r in refs)),
            'median_vs_median_control_median_db': db(a[1]/np.median([r[1] for r in refs]))}


def build_plan():
    old = source_module()
    api = old['BASE']['read']
    prior = json.loads(BEFORE.read_bytes())
    location = tuple(prior['navigation_aid']['reference_use_lon_lat'])
    plan_point = tuple(prior['navigation_aid']['sources']['plan_2015']['wgs84_lon_lat'])
    current = (14 + 33.4151/60, 68 + 49.1067/60)
    winds = prior['shore_wind_farm']['turbines']['url']
    manifest, manifest_source = api(old['GRD'] + 'manifest.safe', 50000)
    prod = ET.fromstring(manifest)
    names = {n.get('role'): n.get('name', '').rsplit('/', 1)[-1] for n in prod.iter()
             if n.tag.split('}')[-1] == 'resource'}
    assert names['Level-0 Product'] == old['RAW_ID'] + '.SAFE'
    measurement = [n.get('href', '') for n in prod.iter() if n.tag.split('}')[-1] == 'fileLocation'
                   and '/measurement/' in n.get('href', '')]
    assert all(any(f'-{pol}-' in path and path.endswith('.tiff') for path in measurement) for pol in ('vh', 'vv'))
    exact_hv, hsource = old['site_height'](location)
    stations, station_receipts = terrain(api, [location, plan_point, current])
    main_height = [exact_hv + q['z'] for q in stations]
    assert all(q['datakilde'] == 'dtm1' and -5 < q['z'] < 15 for q in stations)
    controls, hmeta = nearest_hovden(location, api, exact_hv)
    wind, wind_source = api(winds, 25000)
    wind = json.loads(wind)
    towers = sorted((f['geometry']['x'], f['geometry']['y']) for f in wind['features'])
    assert len(towers) == 14 and not wind.get('exceededTransferLimit')
    basin, basin_source = api(prior['burst_catalogue']['url'], 15000)
    boundary, = json.loads(basin)['SpatialExtent']['HorizontalSpatialDomain']['Geometry']['GPolygons']
    polygon = Polygon([(p['Longitude'], p['Latitude']) for p in boundary['Boundary']['Points']])
    assert all(polygon.covers(Point(t)) for t in towers)
    wind_h, wind_h_receipt = old['site_height'](tuple(np.median(towers, axis=0)))
    coords, tower_controls, tower_meta = farm_controls(towers, api, wind_h, polygon)
    return old, {
        'hovden': [(location, main_height[0]+height) for height in (0, 4.5, 9)] +
                  [(plan_point, main_height[1]), (current, main_height[2])],
        'hovden_background': controls, 'turbines': coords, 'tower_background': tower_controls,
    }, {
        'production_manifest': manifest_source, 'burst_reference': basin_source, 'nve_points': wind_source,
        'hovden_geoid': hsource, 'farm_geoid': wind_h_receipt, 'station_terrain': station_receipts,
        'hovden_controls': hmeta, 'farm_controls': tower_meta,
        'hovden_terrain_elevation': [q['z'] for q in stations],
        'hovden_ground_ellipsoid_m': main_height, 'farm_geoid_m': wind_h,
    }


def one_pol(old, plan, pol):
    annotation, receipt = old['BASE']['read'](old['GRD'] + f'annotation/iw-{pol}.xml', 1_800_000)
    doc = ET.fromstring(annotation)
    image = GRDImage(old, pol, FOCUS_CAP//2)
    projected_centres = {}

    def convert(entry):
        if entry not in projected_centres:
            location, h = entry
            xy, item = old['focused_grid'](doc, location, h)
            assert item['annotation_geometry_checkpoints_within_45km'] >= 5
            assert item['annotation_pixel_projection_error_m_median_P95_max'][1] < 100
            projected_centres[entry] = (xy, item)
        return projected_centres[entry][0]

    def power(entry):
        return window_stats(image, convert(entry))

    prim = plan['hovden'][0]
    arms = [power(p) for p in plan['hovden']]
    surroundings = {kind: [power(p) for p in group] for kind, group in plan['hovden_background'].items()}
    loc = convert(prim)
    wide = image.cutout(loc, 27)
    offsets = np.arange(-27, 28)
    radii = offsets[None, :]**2 + offsets[:, None]**2
    disk = wide[radii<=4**2]
    ring = wide[(radii>=15**2)&(radii<=27**2)]

    totals = {}
    for height in (0, 43.5, 87.0):
        individual_scores = []
        for tower, refs in zip(plan['turbines'], plan['tower_background']):
            if len(refs) < 4:
                continue
            tower_at_height = (tower[0], tower[1]+height)
            measure = local(power(tower_at_height), [power(p) for p in refs[:4]])
            individual_scores.append(measure['peak_vs_median_control_peak_db'])
        assert len(individual_scores) > 0
        totals[str(height)] = {'count': len(individual_scores), 'contrast_db_min_median_max':
                               np.percentile(individual_scores, [0, 50, 100]).tolist(),
                               'target_peak_over_background_median_count': sum(v > 0 for v in individual_scores),
                               'positive_3db_count': sum(v >= 3 for v in individual_scores)}
    return {'calibrated_iw_' + pol: image.receipt(), 'annotation': receipt,
            'hovden_center_range_azimuth': loc.tolist(), 'hovden_annotation_check': projected_centres[prim][1],
            'hovden_labels_in_order': ['established_base', 'established_plus4p5m', 'established_plus9m',
                                       'preliminary_2015_base', 'listed_2026_base'],
            'hovden': [{kind: local(val, refs) for kind, refs in surroundings.items()} for val in arms],
            'center_40m_peak_vs_150_270m_mixed_ring_db': db(np.max(disk)/np.median(ring)),
            'farm_tower_vs_terrain': totals}


def main():
    old, plan, source = build_plan()
    with ThreadPoolExecutor(max_workers=2) as pool:
        branches = dict(zip(('vh', 'vv'), pool.map(lambda pol: one_pol(old, plan, pol), ('vh', 'vv'))))
    total = sum(branches[pol]['calibrated_iw_' + pol]['tiff_bytes'] for pol in branches)
    assert total <= FOCUS_CAP
    return {'same_acquisition': '2BCB L0, DF5A L1, 066_140278_IW3',
            'site_evidence': source, 'both_polarizations': branches, 'combined_image_tiff_bytes': total,
            'imaging_pixel_m': 10, 'radius_reference': '3 x 3 pixels, same-size control peaks',
            'thermal_noise_subtracted': False, 'new_native_rd_reads': 0, 'formal_scored_area_km2': 0,
            'confidence_does_not_imply_unique_scattering_object': True}


if __name__ == '__main__':
    (HERE / 'results.json').write_text(json.dumps(main(), indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf8')
