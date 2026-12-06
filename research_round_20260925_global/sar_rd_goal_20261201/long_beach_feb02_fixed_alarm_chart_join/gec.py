"""Bounded sampling of the exact public, same-capture geocoded image."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import re
import struct

import numpy as np
from PIL import Image
import requests
import tifffile


HEADER_BYTES = 256 << 10
PAYLOAD_CAP = 8 << 20
STAC_SUFFIX = '.stac.v2.json'


def read_range(url, start, size, original=None):
    end = start + size - 1
    with requests.Session() as session:
        session.trust_env = False
        session.auth = lambda request: request
        with session.get(url, headers={'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'},
                         stream=True, timeout=(5, 10)) as response:
            response.raise_for_status()
            content = response.headers.get('Content-Range', '')
            match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', content)
            etag = response.headers.get('ETag')
            if response.status_code != 206 or not match or not etag:
                raise ValueError('No provable GEC byte range')
            a, b, total = map(int, match.groups())
            if (a, b) != (start, end) or b >= total or original not in (None, (etag, total)):
                raise ValueError('Unexpected GEC object version or range')
            data = response.raw.read(size + 1)
            if len(data) != size:
                raise ValueError('Unexpected GEC range body length')
            return data, (etag, total)


def decode_tile(payload, width, height):
    # Wrap a complete independent TIFF LZW tile as one TIFF strip for Pillow/libtiff.
    # The caller checks that the original bytes use the same sample layout and no predictor.
    tags = ((256, 4, width), (257, 4, height), (258, 3, 8), (259, 3, 5), (262, 3, 1),
            (273, 4, 0), (277, 3, 1), (278, 4, height), (279, 4, len(payload)), (284, 3, 1))
    offset = 8 + 2 + len(tags)*12 + 4
    head = b'II' + struct.pack('<HIH', 42, 8, len(tags))
    head += b''.join(struct.pack('<HHII', n, kind, 1, offset if n == 273 else value)
                     for n, kind, value in tags) + b'\0'*4
    with Image.open(BytesIO(head + payload)) as image:
        return np.asarray(image)


def summarize(gec_url, ranks, to_utm):
    head, object_version = read_range(gec_url, 0, HEADER_BYTES)
    with tifffile.TiffFile(BytesIO(head)) as tiff:
        page = tiff.pages[0]
        tags = page.geotiff_tags
        if (page.dtype != np.dtype('uint8') or page.samplesperpixel != 1 or page.compression.name != 'LZW'
                or page.predictor.name != 'NONE' or page.photometric.name != 'MINISBLACK'
                or int(tags['GeographicTypeGeoKey']) != 4326 or int(tags['GTRasterTypeGeoKey']) != 1
                or page.tags['GDAL_NODATA'].value != '0' or not page.is_tiled):
            raise ValueError('Unregistered GEC tile or georeferencing representation')
        affine = np.asarray(tags['ModelTransformation'])
        transform = affine[:2, :2]
        shift = affine[:2, 3]
        # Inverse two-dimensional WGS84 affine at height zero. Pixel-center offset is applied below.
        inverse = np.linalg.inv(transform)
        height, width = page.shape
        th, tw = page.tilelength, page.tilewidth
        across = (width + tw - 1)//tw
        offsets, counts = page.dataoffsets, page.databytecounts
    boxes = {arm: [] for arm in ranks}
    required = set()
    for arm, values in ranks.items():
        for x, y in values[values[:, 0] >= 4, 1:3]:
            gx, gy = to_utm.transform(x + np.array([-75, -75, 75, 75]), y + np.array([-75, 75, -75, 75]),
                                       direction='INVERSE')
            loc = inverse @ (np.stack((gx, gy)) - shift[:, None])
            c0, r0 = np.maximum(np.floor(loc.min(axis=1)).astype(int) - 2, 0)
            c1, r1 = np.minimum(np.ceil(loc.max(axis=1)).astype(int) + 2, (width, height))
            if c0 < c1 and r0 < r1:
                tiles = [(r, c) for r in range(r0//th, (r1-1)//th+1) for c in range(c0//tw, (c1-1)//tw+1)]
                required.update(r*across+c for r, c in tiles)
                boxes[arm].append((x, y, r0, r1, c0, c1, tiles))
    total = sum(counts[i] for i in required)
    if total > PAYLOAD_CAP:
        raise ValueError(f'Preregistered GEC coverage would require {total} bytes, over cap')

    def tile_data(index):
        raw, _ = read_range(gec_url, offsets[index], counts[index], object_version)
        return decode_tile(raw, tw, th), sha256(raw).digest()

    ordered = sorted(required)
    with ThreadPoolExecutor(max_workers=6) as workers:
        blocks = dict(zip(ordered, workers.map(tile_data, ordered), strict=True))
    results = {}
    for arm, values in boxes.items():
        contrasts, peak_rates, annulus_rates = [], [], []
        for x, y, r0, r1, c0, c1, tiles in values:
            field = np.zeros((r1-r0, c1-c0), dtype='uint8')
            for r, c in tiles:
                a, b = max(r0, r*th), min(r1, (r+1)*th)
                p, q = max(c0, c*tw), min(c1, (c+1)*tw)
                tile, _ = blocks[r*across+c]
                field[a-r0:b-r0, p-c0:q-c0] = tile[a-r*th:b-r*th, p-c*tw:q-c*tw]
            col, row = np.meshgrid(np.arange(c0, c1) + .5, np.arange(r0, r1) + .5)
            longitude = transform[0, 0]*col + transform[0, 1]*row + shift[0]
            latitude = transform[1, 0]*col + transform[1, 1]*row + shift[1]
            tx, ty = to_utm.transform(longitude, latitude)
            distance = np.hypot(tx-x, ty-y)
            peak = distance <= 20
            ring = (distance >= 40) & (distance <= 70)
            outer = np.concatenate((distance[0, :], distance[-1, :], distance[:, 0], distance[:, -1]))
            if not np.any(peak) or not np.any(ring) or np.any(outer <= 70):
                continue
            valid = field != 0
            peak_rates.append(float(valid[peak].mean()))
            annulus_rates.append(float(valid[ring].mean()))
            if np.any(ring & valid) and np.any(peak & valid):
                contrasts.append(float(field[peak & valid].max()/np.median(field[ring & valid])))
        results[arm] = {'evaluated_positions': len(contrasts),
                        'display_DN_peak_to_median_range': [min(contrasts), max(contrasts)] if contrasts else None,
                        'smallest_non_nodata_fraction_20m': min(peak_rates, default=None),
                        'smallest_non_nodata_fraction_40_to_70m': min(annulus_rates, default=None)}
    return {'GEC': gec_url, 'type': 'uint8 display DN, same capture, geometrically corrected, uncalibrated',
            'source_bytes': object_version[1], 'etag': object_version[0], 'header_bytes': len(head),
            'header_sha256': sha256(head).hexdigest(), 'tile_ranges': len(blocks), 'compressed_tile_bytes': total,
            'compound_tile_digest': sha256(b''.join(blocks[i][1] for i in ordered)).hexdigest(),
            'source_rows_written': 0, 'groups': results}


def from_stac(stac_url, ranks, to_utm):
    if not stac_url.endswith(STAC_SUFFIX) or 'umbra-open-data-catalog' not in stac_url:
        raise ValueError('Unexpected public provider STAC entry')
    return summarize(stac_url.removesuffix(STAC_SUFFIX) + '_GEC.tif', ranks, to_utm)
