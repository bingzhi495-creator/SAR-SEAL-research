"""Read GEBCO depth provenance at the ordinary historical West operating point."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import sleep
from xml.etree import ElementTree
import json
import runpy

import numpy as np
from pyproj import Transformer
import requests

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ('20200824', '20200910')
ROLES = ('tp', 'explicit_nonship', 'unmatched', 'duplicate', 'ignored')
SIDES = ('all', 'outside_facility')
WMS = 'https://wms.gebco.net/2026/mapserv'
LAYERS = ('GEBCO_2026_TID_2', 'GEBCO_2026_2')
SPACING = 240
RADIUS_CELLS = 48
WMS_CAP = 4096
N_REQUESTS = 359
ETOPO_CAP = 2 * 1024**2
DIRECT = set(range(10, 18))
INDIRECT = set(range(40, 49))
MIXED = {70, 71, 72}


def grid_cells(lon, lat):
    degrees = np.column_stack((lon, lat))
    if not (np.isfinite(degrees).all() and np.all(np.abs(degrees) < [180., 90.])):
        raise ValueError('Unexpected coordinates for local WGS84 sampling')
    return np.floor(degrees * SPACING).astype(int)


def get_values(body, center):
    xml = ElementTree.fromstring(body)
    if xml.tag != 'msGMLOutput':
        raise ValueError('GEBCO response is not feature information')
    values = []
    for layer in LAYERS:
        node = xml.find(f'{layer}_layer/{layer}_feature')
        if node is None:
            values.append(None)
            continue
        xy = tuple(float(node.findtext(axis)) for axis in ('x', 'y'))
        if not np.allclose(xy, center, atol=1e-7, rtol=0):
            raise ValueError('A GEBCO response returned a different grid center')
        values.append(int(node.findtext('value_list')))
    tid, elevation = values
    if tid is not None and tid not in DIRECT | INDIRECT | MIXED | {0}:
        raise ValueError('Undocumented GEBCO source type')
    if elevation is not None and not -12000 < elevation < 9000:
        raise ValueError('Unexpected GEBCO elevation range')
    return tid, elevation


def request_pixel(cell):
    col, row = cell
    radius = RADIUS_CELLS
    count = 2 * radius + 1
    bounds = ((row-radius)/SPACING, (col-radius)/SPACING,
              (row+radius+1)/SPACING, (col+radius+1)/SPACING)
    layers = ','.join(LAYERS)
    params = dict(service='WMS', request='GetFeatureInfo', version='1.3.0', crs='EPSG:4326',
                  bbox=','.join(f'{edge:.12f}' for edge in bounds), width=count, height=count,
                  i=radius, j=radius, layers=layers, query_layers=layers, styles='',
                  format='image/png', info_format='application/vnd.ogc.gml')
    center = ((col + .5) / SPACING, (row + .5) / SPACING)
    with requests.get(WMS, params=params, auth=lambda req: req, timeout=(6, 12),
                      headers={'Accept-Encoding': 'identity'}, stream=True) as response:
        response.raise_for_status()
        body = response.raw.read(WMS_CAP + 1, decode_content=True)
    if len(body) > WMS_CAP:
        raise ValueError('GEBCO response exceeded the real-read cap')
    return get_values(body, center), len(body), sha256(body).hexdigest()


def source_class(tid):
    if tid is None:
        return 'missing'
    if tid in DIRECT:
        return 'direct'
    if tid in INDIRECT:
        return 'indirect'
    if tid in MIXED:
        return 'mixed_or_unknown'
    if tid == 0:
        return 'land'
    raise ValueError('Unexpected source type')


def band(elevation):
    if elevation is None or not np.isfinite(elevation):
        return 'missing'
    if elevation < -25:
        return 'below_-25m'
    if elevation < 0:
        return 'shallow'
    return 'nonnegative'


def alignment(gebco, etopo):
    if 'missing' in (gebco, etopo):
        return 'missing'
    if gebco == etopo == 'shallow':
        return 'both_shallow'
    if gebco == 'shallow':
        return 'gebco_only_shallow'
    if etopo == 'shallow':
        return 'etopo_only_shallow'
    return 'neither_shallow'


def aggregate(cells, pixels, depth, roles, outside):
    records = []
    for raw_cell, raw_depth, role, exterior in zip(cells, depth, roles, outside):
        cell = tuple(raw_cell)
        tid, value = pixels[cell]
        topographies = band(value), band(raw_depth)
        records.append((role, exterior, cell, tid, source_class(tid), topographies))
    tables = {}
    for side in SIDES:
        domain = [x for x in records if side == 'all' or x[1]]
        tables[side] = {}
        for role in ROLES:
            matching = [x for x in domain if x[0] == role]
            tables[side][role] = dict(
                n=len(matching), unique_cells=len({x[2] for x in matching}),
                tid_codes=dict(Counter(str(x[3]) for x in matching)),
                source_classes=dict(Counter(x[4] for x in matching)),
                gebco_bands=dict(Counter(x[5][0] for x in matching)),
                etopo_bands=dict(Counter(x[5][1] for x in matching)),
                etopo_shallow_source_classes=dict(Counter(x[4] for x in matching if x[5][1] == 'shallow')),
                alignment=dict(Counter(alignment(*x[5]) for x in matching)),
            )
    return tables


def load_annotation_inputs(project, data, scenes):
    facility = runpy.run_path(str(PUBLIC / 'west_residual_reference_subtypes/facility.py'))
    catalogue = runpy.run_path(str(PUBLIC / 'west_facility_conditional/catalog.py'))
    catalogue['catalogue'].__globals__['get'] = facility['read_json']
    etopo = runpy.run_path(str(PUBLIC / 'west_mixed_bathymetry_recheck/study.py'))
    etopo['join_request'].__globals__['CAP'] = ETOPO_CAP
    prior = json.loads((PUBLIC / 'west_mixed_bathymetry_recheck/results.json').read_bytes())
    table = {}
    for day in DAYS:
        frame = scenes[day]
        xy, zone, roles = (frame[key] for key in ('centers', 'zone', 'role'))
        transform = Transformer.from_crs(32600 + zone, 4326, always_xy=True)
        cells = grid_cells(*transform.transform(*xy.T))
        for attempt in range(3):
            try:
                locations, _ = facility['measure_sites'](catalogue, scenes['scoring'][0], project, data, day, frame['calls'])
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                sleep(attempt + 1)
        outside = ~locations['site50']
        old = prior['by_day'][day]['outside_facility_by_role']
        if dict(Counter(roles[outside])) != old:
            raise ValueError('Public coastal-facility strata differ from the prior replay')
        depths, receipt = etopo['depth'](xy[:, None, :], zone)
        shallow = (depths[:, 0] >= -25) & (depths[:, 0] < 0) & outside
        old_shallow = prior['by_day'][day]['layers']['outside_facility_native']['native']
        for role in ROLES:
            if np.count_nonzero(shallow & (roles == role)) != old_shallow[role].get('1', 0):
                raise ValueError('In-place ETOPO selection failed prior-stratum replay')
        table[day] = (cells, depths[:, 0], roles, outside, receipt)
    return table


def run(project, data):
    exact = runpy.run_path(str(PUBLIC / 'west_mixed_exact_cross_track_replay/study.py'))
    # GEBCO uses geometry only. Never request old cross-track waveforms.
    phases, all_frames, _ = exact['replay'](project, data, HERE / 'absent_cross_track_scratch')
    locked = phases['historical']['baseline']
    if (locked['tp'], locked['fp'], locked['breakdown']['explicit_nonship']) != (133, 207, 29):
        raise ValueError('Canonical operating point changed')
    table = load_annotation_inputs(project, data, all_frames['historical'])
    unique = sorted({tuple(cell) for day in DAYS for cell in table[day][0]})
    if not 1 <= len(unique) <= N_REQUESTS:
        raise ValueError('Exceeded the preset unique-cell cap')
    print(f'Verified original point. Querying {len(unique)} unique GEBCO cells.', flush=True)
    with ThreadPoolExecutor(max_workers=6) as executor:
        responses = list(executor.map(request_pixel, unique))
    pixels = dict(zip(unique, (x[0] for x in responses)))
    result = dict(baseline=locked, by_day={},
                  gebco=dict(url=WMS, layers=LAYERS, requests=len(unique),
                             response_bytes=sum(x[1] for x in responses),
                             response_hash=sha256(''.join(x[2] for x in responses).encode()).hexdigest()),
                  ordinary_coherence_public_bytes=phases['historical']['coherence_public_bytes'],
                  new_sar_vh_bytes=0, training_updates=0, formal_scored_area_km2=0,
                  protocol_sha256=sha256((HERE / 'PROTOCOL_ZH.md').read_bytes()).hexdigest())
    for day, (cells, depth, roles, outside, etopo) in table.items():
        result['by_day'][day] = dict(n=len(roles), unique_cells=len({tuple(x) for x in cells}),
                                    etopo_receipt=etopo, roles=aggregate(cells, pixels, depth, roles, outside))
    return result


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('data', type=Path)
    options = parser.parse_args()
    result = run(options.project.resolve(), options.data.resolve())
    target = HERE / 'results.json'
    target.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf8')
