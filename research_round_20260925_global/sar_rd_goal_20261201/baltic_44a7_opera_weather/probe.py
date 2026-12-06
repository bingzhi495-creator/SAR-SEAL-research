import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import io
import json
from pathlib import Path

import h5py
import numpy as np
from pyproj import CRS, Transformer
import requests
from shapely import contains_xy
from shapely.geometry import Polygon


CMR = 'https://cmr.earthdata.nasa.gov/search/granules.json'
SOURCE = 'https://s3.waw3-1.cloudferro.com/openradar-archive/2024/10/26/OPERA/COMP'
FOOTPRINTS = {'raw_mother': 'G3275891210-ASF', 'iw3_group_1': 'G3275916855-ASF',
              'iw3_group_4': 'G3275916926-ASF'}
FRAMES = ('0505', '0510', '0515')
THRESHOLDS_DBZ = (0, 10, 20, 30)


def public_read(url, limit, params=None):
    with requests.Session() as s:
        s.auth = lambda request: request
        with s.get(url, params=params, allow_redirects=False, stream=True,
                   timeout=(12, 20)) as response:
            if response.status_code != 200:
                raise ValueError(f'Expected public publisher HTTP 200, received {response.status_code}')
            data = bytearray()
            for piece in response.iter_content(65536):
                data.extend(piece)
                if len(data) > limit:
                    raise ValueError('Publisher object exceeds byte limit')
    return bytes(data)


def footprints():
    results = {}
    for key, concept in FOOTPRINTS.items():
        data = public_read(CMR, 50_000, {'concept_id': concept})
        entries = json.loads(data)['feed']['entry']
        if len(entries) != 1 or entries[0]['id'] != concept:
            raise ValueError('CMR granule lookup was not unique')
        entry = entries[0]
        groups = entry['polygons']
        if len(groups) != 1 or len(groups[0]) != 1:
            raise ValueError('Unexpected CMR polygon geometry')
        coords = [float(x) for x in groups[0][0].split()]
        results[key] = (list(zip(coords[1::2], coords[::2])),
                        (entry['time_start'], entry['time_end']))
    return results


def text(value):
    return value.decode('ascii') if isinstance(value, bytes) else str(value)


def window_utc(meta):
    times = [datetime.strptime(text(meta[prefix + 'date']) + text(meta[prefix + 'time']),
                               '%Y%m%d%H%M%S').replace(tzinfo=timezone.utc)
             for prefix in ('start', 'end')]
    return tuple(stamp.isoformat().replace('+00:00', 'Z') for stamp in times)


def grid_projection(attributes):
    crs = CRS.from_proj4(text(attributes['projdef']))
    projection = Transformer.from_crs('EPSG:4326', crs, always_xy=True)
    dx, dy = attributes['xscale'], attributes['yscale']
    cols, rows = int(attributes['xsize']), int(attributes['ysize'])
    upper = np.array(projection.transform(attributes['UL_lon'], attributes['UL_lat']))
    lower = np.array(projection.transform(attributes['LR_lon'], attributes['LR_lat']))
    if not np.allclose(lower - upper, (dx * cols, -dy * rows), rtol=0, atol=0.02):
        raise ValueError('ODIM Cartesian corner metadata disagrees with the reported grid')
    return projection, upper, dx, dy, cols, rows


def count_polygon(data, quality, metadata, quality_metadata, polygon, grid):
    project, origin, dx, dy, cols, rows = grid
    x0, y0 = origin
    # Subdivide long segments before projection to preserve the WGS84 CMR outline.
    polygon = polygon.segmentize(0.01)
    xs, ys = project.transform(*polygon.exterior.xy)
    projected = Polygon(zip(xs, ys))
    xmin, ymin, xmax, ymax = projected.bounds
    col0 = max(0, int(np.floor((xmin - x0) / dx)))
    col1 = min(cols, int(np.ceil((xmax - x0) / dx)))
    row0 = max(0, int(np.floor((y0 - ymax) / dy)))
    row1 = min(rows, int(np.ceil((y0 - ymin) / dy)))
    xx, yy = np.meshgrid(x0 + (np.arange(col0, col1) + 0.5) * dx,
                         y0 - (np.arange(row0, row1) + 0.5) * dy)
    selection = contains_xy(projected, xx, yy)
    raw = data[row0:row1, col0:col1][selection]
    qr = quality[row0:row1, col0:col1][selection]
    no_data = raw == metadata['nodata']
    undetect = raw == metadata['undetect']
    reflectivity = raw[~(no_data | undetect)] * metadata['gain'] + metadata['offset']
    ok_quality = qr != quality_metadata['nodata']
    populated_quality = qr[ok_quality] * quality_metadata['gain'] + quality_metadata['offset']
    return {'grid_cell_centers': len(raw), 'no_data': int(no_data.sum()),
            'undetect': int(undetect.sum()), 'numeric_dbz': len(reflectivity),
            'at_least_dbz': {str(t): int((reflectivity >= t).sum()) for t in THRESHOLDS_DBZ},
            'maximum_numeric_dbz': float(reflectivity.max()) if len(reflectivity) else None,
            'quality_numeric_cells': len(populated_quality), 'quality_positive_cells':
            int((populated_quality > 0).sum())}


def analyze(frame, scene):
    url = f'{SOURCE}/OPERA@20241026T{frame}@0@DBZH.h5'
    body = public_read(url, 3_000_000)
    with h5py.File(io.BytesIO(body), 'r') as h5:
        product = h5['dataset1']
        variable = product['data1']
        metadata = variable['what'].attrs
        quality = variable['quality1']
        grid = grid_projection(h5['where'].attrs)
        if text(h5['what'].attrs['object']) != 'COMP' or text(metadata['quantity']) != 'DBZH':
            raise ValueError('Unexpected weather radar product')
        if variable['data'].shape != (grid[5], grid[4]) or quality['data'].shape != variable['data'].shape:
            raise ValueError('Unexpected reflectivity or quality grid dimension')
        utc = window_utc(product['what'].attrs)
        nodes = set(n.strip() for n in text(h5['how'].attrs['nodes']).split(','))
        masks = {}
        for key, (outline, timestamps) in scene.items():
            counts = count_polygon(variable['data'], quality['data'], metadata, quality['what'].attrs,
                                   Polygon(outline), grid)
            masks[key] = {'satellite_cmr_utc': timestamps,
                          'inside_composite_contributing_time_window':
                          utc[0] <= timestamps[0] and utc[1] >= timestamps[1], **counts}
        return {'observation_window_utc': utc, 'product_object': 'COMP',
                'composite_product': text(product['what'].attrs['product']),
                'domain': 'EUMETNET multi-radar weather composite',
                'quality_task': text(quality['how'].attrs['task']),
                'n_listed_node_ids': len(nodes),
                'danish_node_ids': sorted(n for n in nodes if n.startswith('dk')),
                'bornholm_dkbor_listed': 'dkbor' in nodes,
                'http': 200, 'asset': url, 'bytes': len(body), 'projected_pixel_size_m': list(grid[2:4]),
                'nominal_cmr_footprints': masks}


def run():
    scene = footprints()
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {frame: pool.submit(analyze, frame, scene) for frame in FRAMES}
        return {'cmr_source': CMR, 'footprint_concept_ids': FOOTPRINTS,
                'source_documentation': 'https://eumetnet.github.io/openradardata-documentation/',
                'license': 'CC BY 4.0 (credit EUMETNET OPERA)',
                'frame_receipts': {frame: result.result() for frame, result in jobs.items()},
                'pixel_rule': 'Only 1 km projected cell centers within each nominal polygon, no sea mask.',
                'water_or_vessel_truth_cells': 0, 'eligible_ship_references': 0,
                'sar_or_rd_bytes_read': 0, 'weather_objects_persisted_by_replay': 0}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Read aggregate OPERA reflectivity over CMR nominal footprints.')
    parser.add_argument('output', type=Path)
    arguments = parser.parse_args()
    arguments.output.write_text(json.dumps(run(), indent=2) + '\n', encoding='utf-8')
