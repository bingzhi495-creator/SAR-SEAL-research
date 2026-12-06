import argparse
from calendar import isleap
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import io
import json
from pathlib import Path
import re
from urllib.parse import quote
from xml.etree import ElementTree

import h5py
import numpy as np
import requests
from shapely import contains_xy
from shapely.geometry import Polygon, shape


BUCKET = 'https://noaa-goes16.s3.amazonaws.com'
CMR = 'https://cmr.earthdata.nasa.gov/search/granules.json'
CDSE = 'https://catalogue.dataspace.copernicus.eu/odata/v1/Products(9484cbcc-c1d0-48d8-0de6-01075648256d)'
WINDOW_BYTES = 16_384
PER_ASSET_LIMIT = 1_500_000


def anonymous():
    session = requests.Session()
    session.trust_env = False
    return session


def public_get(url, limit, params=None):
    with anonymous() as session:
        with session.get(url, params=params, timeout=(10, 18), allow_redirects=False, stream=True) as res:
            if res.status_code != 200:
                raise ValueError(f'Public catalogue HTTP {res.status_code}')
            data = res.raw.read(limit + 1, decode_content=True)
            if len(data) > limit:
                raise ValueError('Public catalogue response exceeds budget')
            return data


class RangeReader(io.RawIOBase):
    """Supply random-access HDF5 reads from bounded, validated HTTP ranges."""

    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.position = 0
        self.bytes = 0
        self.blocks = {}
        self.session = anonymous()

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def tell(self):
        return self.position

    def _block(self, index):
        if index not in self.blocks:
            begin = index * WINDOW_BYTES
            end = min(self.size, begin + WINDOW_BYTES) - 1
            length = end - begin + 1
            if self.bytes + length > PER_ASSET_LIMIT:
                raise ValueError('Asset range reads exceeded budget')
            with self.session.get(self.url, timeout=(10, 18), stream=True, allow_redirects=False,
                                  headers={'Range': f'bytes={begin}-{end}'}) as res:
                if res.status_code != 206 or res.headers.get('Content-Range') != f'bytes {begin}-{end}/{self.size}':
                    raise ValueError(f'Asset range response invalid, HTTP {res.status_code}')
                data = res.raw.read(length + 1)
                if len(data) != length:
                    raise ValueError('Asset short read')
            self.bytes += length
            self.blocks[index] = data
        return self.blocks[index]

    def read(self, length=-1):
        available = self.size - self.position
        length = available if length < 0 else min(length, available)
        if length <= 0:
            return b''
        begin = self.position
        self.position += length
        first = begin // WINDOW_BYTES
        last = (self.position - 1) // WINDOW_BYTES
        data = b''.join(self._block(index) for index in range(first, last + 1))
        offset = begin % WINDOW_BYTES
        return data[offset:offset + length]

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def close(self):
        self.session.close()
        super().close()


def seconds(value):
    return datetime.strptime(value.rstrip('Z'), '%Y-%m-%dT%H:%M:%S.%f')


def key_times(key):
    markers = re.search(r'_s(\d{14})_e(\d{14})_', key).groups()
    return tuple(datetime.strptime(value, '%Y%j%H%M%S%f') for value in markers)


def scene_inputs():
    ecuador = json.loads(public_get(CMR, 48_000, {'concept_id': 'G2357454051-ASF'}))['feed']['entry'][0]
    if ecuador['id'] != 'G2357454051-ASF' or ecuador['collection_concept_id'] != 'C1214470561-ASF':
        raise ValueError('Unexpected RAW parent')
    raw = [float(v) for v in ecuador['polygons'][0][0].split()]
    chile = json.loads(public_get(CDSE, 48_000))
    if not chile['Name'].endswith('002CF3_C426.SAFE'):
        raise ValueError('Unexpected CDSE RAW parent')
    return {
        'ADC5': {'utc': [ecuador['time_start'], ecuador['time_end']],
                 'geometry': Polygon(zip(raw[1::2], raw[::2])), 'id': ecuador['id']},
        'C426': {'utc': [chile['ContentDate']['Start'], chile['ContentDate']['End']],
                 'geometry': shape(chile['GeoFootprint']), 'id': chile['Id']},
    }


def find_asset(product, start, end, only_band=None):
    prefix = f'{product}/{start:%Y/%j/%H}/'
    body = public_get(BUCKET, 60_000, {'list-type': 2, 'prefix': prefix, 'max-keys': 120})
    root = ElementTree.fromstring(body)
    if root.findtext('{*}IsTruncated') != 'false':
        raise ValueError('S3 hourly list truncated')
    matching = []
    for item in root.findall('{*}Contents'):
        key = item.findtext('{*}Key')
        if only_band and only_band not in key.rsplit('/', 1)[-1]:
            continue
        first, last = key_times(key)
        if first <= start and end <= last:
            matching.append((f'{BUCKET}/{quote(key)}', int(item.findtext('{*}Size'))))
    if len(matching) != 1:
        raise ValueError('Public archive did not identify exactly one covering scan')
    url, size = matching[0]
    return url, size, len(body)


def scalar(value):
    return float(np.asarray(value).reshape(-1)[0])


def unpack(dataset, raw):
    return raw.astype(np.float64) * scalar(dataset.attrs.get('scale_factor', 1)) + scalar(dataset.attrs.get('add_offset', 0))


def fixed_grid_polygon(geom, metadata):
    # NOAA ABI geostationary fixed grid, viewing angles for the x sweep axis.
    if metadata['sweep_angle_axis'] != b'x':
        raise ValueError('Unexpected viewing geometry')
    longitude, latitude = np.radians(np.asarray(geom.segmentize(0.01).exterior.coords).T)
    delta = longitude - np.radians(scalar(metadata['longitude_of_projection_origin']))
    a = scalar(metadata['semi_major_axis'])
    b = scalar(metadata['semi_minor_axis'])
    h = scalar(metadata['perspective_point_height']) + a
    e_squared = 1 - (b / a) ** 2
    phi = np.arctan((b / a) ** 2 * np.tan(latitude))
    radius = b / np.sqrt(1 - e_squared * np.cos(phi) ** 2)
    u = h - radius * np.cos(phi) * np.cos(delta)
    v = -radius * np.cos(phi) * np.sin(delta)
    w = radius * np.sin(phi)
    visible = h * (h - u) >= a*a
    if not visible.all():
        raise ValueError('Target polygon is partially outside the geostationary visible disk')
    return Polygon(zip(np.arcsin(-v / np.sqrt(u*u + v*v + w*w)), np.arctan2(w, u)))


def counts(values, mapping):
    meanings = mapping['flag_meanings'].decode().split()
    flags = mapping['flag_values']
    report = {key: int((values == flag).sum()) for key, flag in zip(meanings, flags)}
    report['unclassified_or_fill'] = len(values) - sum(report.values())
    return report


def midpoint_solar_elevation(scene):
    # NOAA GML's approximate, uncorrected geometric solar elevation at polygon center.
    first, last = map(seconds, scene['utc'])
    time = first + (last - first) / 2
    point = scene['geometry'].centroid
    minutes = time.hour * 60 + time.minute + time.second / 60
    angle = 2 * np.pi * (time.timetuple().tm_yday - 1 + (minutes / 60 - 12) / 24)
    angle /= 365 + isleap(time.year)
    equation = 229.18 * (0.000075 + 0.001868*np.cos(angle) - 0.032077*np.sin(angle)
                         - 0.014615*np.cos(2*angle) - 0.040849*np.sin(2*angle))
    declination = (0.006918 - 0.399912*np.cos(angle) + 0.070257*np.sin(angle)
                   - 0.006758*np.cos(2*angle) + 0.000907*np.sin(2*angle)
                   - 0.002697*np.cos(3*angle) + 0.001480*np.sin(3*angle))
    hour = np.radians((minutes + equation + 4 * point.x) / 4 - 180)
    latitude = np.radians(point.y)
    elevation = np.arcsin(np.sin(latitude)*np.sin(declination)
                          + np.cos(latitude)*np.cos(declination)*np.cos(hour))
    return round(float(np.degrees(elevation)), 2)


def analyze(scene, product, band=None):
    start, end = map(seconds, scene['utc'])
    url, size, catalogue_bytes = find_asset(product, start, end, band)
    with RangeReader(url, size) as remote:
        with h5py.File(remote, 'r') as f:
            scan_utc = tuple(f.attrs['time_coverage_' + k].decode() for k in ('start', 'end'))
            if not seconds(scan_utc[0]) <= start <= end <= seconds(scan_utc[1]):
                raise ValueError('Asset metadata scan interval does not cover RAW parent')
            geom = fixed_grid_polygon(scene['geometry'], f['goes_imager_projection'].attrs)
            x = unpack(f['x'], f['x'][:])
            y = unpack(f['y'], f['y'][:])
            min_x, min_y, max_x, max_y = geom.bounds
            ix = np.flatnonzero((x >= min_x) & (x <= max_x))
            iy = np.flatnonzero((y >= min_y) & (y <= max_y))
            grid_x, grid_y = np.meshgrid(x[ix], y[iy])
            inside = contains_xy(geom, grid_x, grid_y)
            crop = (slice(iy[0], iy[-1] + 1), slice(ix[0], ix[-1] + 1))
            q = f['DQF']
            quality = q[crop][inside]
            flags = counts(quality, q.attrs)
            if band:
                data = f['CMI']
                raw = data[crop][inside]
                valid = (quality == 0) & (raw != scalar(data.attrs['_FillValue']))
                obs = unpack(data, raw[valid])
                result = {'good_quality_reflectance_count': len(obs), 'good_quality_reflectance_median':
                          float(np.median(obs)) if len(obs) else None}
            else:
                data = f['ACM']
                result = {'good_quality_acm': counts(data[crop][inside][quality == 0], data.attrs)}
    return {'product': product, 'url': url, 'object_bytes': size, 'catalogue_bytes': catalogue_bytes,
            'range_payload_bytes': remote.bytes, 'http_206_requests': len(remote.blocks), 'scan_utc': scan_utc,
            'nominal_parent_polygon_pixel_centers': int(inside.sum()), 'dqf': flags, **result}


def run():
    scenes = scene_inputs()
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {code: {'cloud_mask': pool.submit(analyze, scene, 'ABI-L2-ACMF'),
                'red_visible': pool.submit(analyze, scene, 'ABI-L2-CMIPF', 'C02_G16')}
                for code, scene in scenes.items()}
        return {'sources': {'cmr': CMR, 'cdse': CDSE, 'noaa': BUCKET}, 'cases': {
            code: {'parent_id': scenes[code]['id'], 'raw_parent_utc': scenes[code]['utc'],
                   'approx_sun_elevation_deg_at_raw_centroid_and_midtime': midpoint_solar_elevation(scenes[code]),
                   **{kind: job.result() for kind, job in products.items()}} for code, products in jobs.items()},
                'scan_interval_not_local_pixel_timestamp': True, 'pixel_centers_not_water_masked': True,
                'ship_labels_added': 0, 'sar_payload_bytes': 0, 'remote_asset_files_persisted': 0}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('output', type=Path)
    opts = p.parse_args()
    opts.output.write_text(json.dumps(run(), indent=2) + '\n', encoding='utf-8')
