"""Exact anonymous byte ranges for the same-take Valencia full-resolution VH GeoTIFF."""

from hashlib import sha256
from io import BytesIO
import zlib

import numpy as np
import requests
import tifffile
from urllib3.exceptions import HTTPError

COG_BYTES = 575998229
PREFIX_BYTES = 262144
GRD_CAP = 6 * 1024**2
PROBE_PREFIX_ALREADY_READ = 2 * PREFIX_BYTES


class BoundedCog:
    def __init__(self, url):
        self.url = url
        self.used = 0
        self.etag = None
        self.by_tile = {}

    def range(self, start, count):
        if count <= 0 or not 0 <= start < start + count <= COG_BYTES or self.used + count + PROBE_PREFIX_ALREADY_READ > GRD_CAP:
            raise ValueError("GRD budget or object interval would be exceeded")
        last = start + count - 1
        limits = f"bytes {start}-{last}/{COG_BYTES}"
        headers = {"Range": f"bytes={start}-{last}", "Accept-Encoding": "identity"}
        if self.etag is not None:
            headers["If-Match"] = self.etag
        for env in (False, True, False):
            try:
                with requests.Session() as session:
                    session.trust_env = env
                    session.auth = lambda req: req
                    with session.get(self.url, headers=headers, allow_redirects=False, timeout=(5, 12), stream=True) as r:
                        if (r.status_code != 206 or r.headers.get("Content-Range") != limits
                                or r.headers.get("Content-Length") != str(count)):
                            continue
                        etag = r.headers.get("ETag")
                        if not etag or (self.etag and etag != self.etag):
                            raise ValueError("GeoTIFF object version changed")
                        # Charge a verified response body before reading, even if its transport is interrupted.
                        self.used += count
                        blob = r.raw.read(count)
                        if len(blob) != count:
                            raise ValueError("Truncated verified TIFF range")
                        self.etag = etag
                        return blob
            except requests.RequestException:
                continue
            except HTTPError as error:
                raise OSError("Interrupted exact GeoTIFF interval after response-body admission") from error
        raise OSError("No exact anonymous response to the official TIFF interval")

    def header(self):
        prefix = self.range(0, PREFIX_BYTES)
        self.prefix_sha256 = sha256(prefix).hexdigest()
        with tifffile.TiffFile(BytesIO(prefix)) as case:
            main = case.pages[0]
            if (main.shape != (16678, 26185) or main.tilelength != 1024 or main.tilewidth != 1024
                    or main.dtype != np.dtype('uint16') or main.compression != tifffile.COMPRESSION.ADOBE_DEFLATE
                    or main.predictor != tifffile.PREDICTOR.NONE
                    or case.byteorder != '<'):
                raise ValueError("Official COG differs from verified full-res little-endian DEFLATE tiled layout")
            self.shape = main.shape
            self.tile_shape = (1024, 1024)
            self.offsets = main.dataoffsets
            self.sizes = main.databytecounts
            self.ties = np.reshape(main.tags['ModelTiepointTag'].value, (-1, 6))
            self.ntiles_x = (main.shape[1] + main.tilewidth - 1) // main.tilewidth
            keys = main.geotiff_tags
            if len(self.ties) != 210 or keys.get("GeographicTypeGeoKey") != 4326 or main.tags['GDAL_NODATA'].value != '0':
                raise ValueError("Unexpected COG tie-point or CRS representation")

    def tiles_for(self, y, x):
        return y // self.tile_shape[0] * self.ntiles_x + x // self.tile_shape[1]

    def load(self, tile):
        if tile not in self.by_tile:
            packed = self.range(self.offsets[tile], self.sizes[tile])
            h, w = self.tile_shape
            unpacker = zlib.decompressobj()
            plain = unpacker.decompress(packed, 2 * h * w + 1)
            if len(plain) != 2 * h * w or not unpacker.eof:
                raise ValueError("Decoded full-resolution TIFF block has unexpected size")
            self.by_tile[tile] = np.frombuffer(plain, dtype='<u2').reshape((h, w))
        return self.by_tile[tile]

    def read_points(self, y, x):
        values = np.zeros(len(y), dtype=np.uint16)
        ids = self.tiles_for(y, x)
        for t in np.unique(ids):
            pick = ids == t
            values[pick] = self.load(int(t))[y[pick] % self.tile_shape[0], x[pick] % self.tile_shape[1]]
        return values
