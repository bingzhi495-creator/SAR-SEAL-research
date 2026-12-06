"""Strict bounded anonymous sparse reads of the public ESA WorldCover COGs."""

from collections import Counter, OrderedDict
from io import BytesIO
import re
import zlib

import numpy as np
import requests
import tifffile

HOST = "https://esa-worldcover.s3.eu-central-1.amazonaws.com"
ALIAS = "https://s3.eu-central-1.amazonaws.com/esa-worldcover"
ROOT = "/v100/2020/map/ESA_WorldCover_10m_2020_v100_"
CAP = 18 << 20
HEADER = 262144


def naming(north, east):
    return f"{'N' if north >= 0 else 'S'}{abs(north):02d}{'E' if east >= 0 else 'W'}{abs(east):03d}"


class WorldCover:
    def __init__(self):
        self.size = 0
        self.metadata = {}
        self.cache = OrderedDict()
        self.transport = Counter()
        self.reads = Counter()

    def span(self, key, start, length):
        if length <= 0:
            return None
        high = start + length - 1
        for host in (HOST, ALIAS):
            if self.size + length > CAP:
                self.transport["global_budget"] += 1
                return None
            try:
                with requests.get(f"{host}{ROOT}{key}_Map.tif", headers={"Range": f"bytes={start}-{high}",
                                                                       "Accept-Encoding": "identity"},
                                  params={"range_block": f"{start}-{high}"}, timeout=(5, 9),
                                  stream=True, allow_redirects=False) as response:
                    self.transport[f"http_{response.status_code}"] += 1
                    span = response.headers.get("Content-Range", "")
                    if response.status_code != 206 or not re.fullmatch(fr"bytes {start}-{high}/\d+", span):
                        continue
                    if int(response.headers.get("Content-Length", "-1")) != length:
                        continue
                    body = response.raw.read(length)
                    self.size += len(body)
                    if len(body) == length:
                        return body
            except (requests.RequestException, ValueError, OSError) as exc:
                self.transport[type(exc).__name__] += 1
        return None

    def overview(self, key):
        if key in self.metadata:
            return self.metadata[key]
        raw = self.span(key, 0, HEADER)
        if raw is None:
            self.metadata[key] = None
            return None
        with tifffile.TiffFile(BytesIO(raw)) as tif:
            p = tif.pages[0]
            if not p.is_tiled or p.compression != 8 or p.predictor != 1 or p.dtype != np.dtype("uint8"):
                raise ValueError("unexpected public WorldCover COG layout")
            if (p.tilelength, p.tilewidth, p.shape) != (1024, 1024, (36000, 36000)):
                raise ValueError("unexpected map resolution")
            keys = p.tags["GeoKeyDirectoryTag"].value
            if (2048, 0, 1, 4326) not in tuple(zip(*[iter(keys[4:])]*4)):
                raise ValueError("WorldCover CRS mismatch")
            origin = p.tags["ModelTiepointTag"].value
            scale = p.tags["ModelPixelScaleTag"].value[:2]
            if origin[:3] != (0., 0., 0.):
                raise ValueError("unexpected WorldCover raster origin")
            self.metadata[key] = origin[3:5], scale, p.dataoffsets, p.databytecounts
        return self.metadata[key]

    def tile(self, key, num, sources):
        if (key, num) in self.cache:
            self.cache.move_to_end((key, num))
            return self.cache[key, num]
        offsets, lengths = sources
        raw = self.span(key, offsets[num], lengths[num])
        out = None if raw is None else np.frombuffer(zlib.decompress(raw), dtype=np.uint8).reshape(1024, 1024)
        self.reads["missing_block" if out is None else "decoded_block"] += 1
        self.cache[key, num] = out
        if len(self.cache) > 12:
            self.cache.popitem(last=False)
        return out

    def points(self, longitude, latitude):
        xy = np.column_stack((longitude.ravel(), latitude.ravel()))
        zones = 3 * np.floor(xy / 3.).astype(int)
        sectors, ind = np.unique(zones, axis=0, return_inverse=True)
        output = np.zeros(len(xy), dtype=np.uint8)
        for ordinal, (east, north) in enumerate(sectors):
            key = naming(north, east)
            p = self.overview(key)
            if p is None:
                continue
            origin, scale, *offsets = p
            if origin != (east, north+3):
                raise ValueError("WorldCover COG does not match candidate tile location")
            selects = np.flatnonzero(ind == ordinal)
            cr = np.floor((xy[selects]-origin)/[scale[0], -scale[1]]).astype(int)
            if np.any(cr<0) or np.any(cr>=36000):
                raise ValueError("candidate misindexed outside selected map")
            c, r = cr.T
            block = (r//1024)*36 + c//1024
            for num in np.unique(block):
                valid = block==num
                tile = self.tile(key, num, offsets)
                if tile is not None:
                    output[selects[valid]] = tile[r[valid] % 1024, c[valid] % 1024]
        return output.reshape(longitude.shape)

    def receipt(self):
        return dict(network_bytes=self.size, cap_bytes=CAP, transport=dict(self.transport), decoded=dict(self.reads),
                    verified_headers=sum(x is not None for x in self.metadata.values()),
                    unavailable_headers=sum(x is None for x in self.metadata.values()))
