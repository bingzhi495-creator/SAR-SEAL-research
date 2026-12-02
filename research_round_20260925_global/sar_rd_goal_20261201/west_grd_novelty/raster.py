"""Point sampling of public Sentinel-1 VH GRD, with optional bounded byte ranges."""

from collections import OrderedDict
from io import BytesIO
from pathlib import Path
import re
import stat
import sys
from urllib.error import URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import uniform_filter
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "west_seed_consensus"))
from early_reference import inverse_utm

CACHE_LIMIT = 32
HEADER_SIZE = 256 * 1024
ANNOTATION_LIMIT = 4 * 1024 * 1024
BYTE_LIMIT = 192 * 1024 * 1024
HOST = "sentinel-s1-l1c.s3.eu-central-1.amazonaws.com"
PRODUCT_ID = re.compile(r"S1[AB]_IW_GRDH_1SDV_\d{8}T\d{6}_\d{8}T\d{6}_\d{6}_[0-9A-F]{6}_[0-9A-F]{4}")


def public_asset(url, product, asset):
    parts = urlsplit(url)
    suffix = f"/{product}/{asset}"
    if (parts.scheme != "https" or parts.netloc != HOST or parts.query or parts.fragment
            or not parts.path.startswith("/GRD/") or not parts.path.endswith(suffix)):
        raise ValueError(f"Expected public Sentinel-1 {asset} for the declared product")
    return url


def ordinary_file(path):
    """Return an existing ordinary file, rejecting private and linked paths."""
    for item in reversed((path, *path.parents)):
        if item.name.casefold() == "private" or item.is_symlink():
            raise ValueError(f"Non-ordinary raster location: {item}")
        try:
            info = item.lstat()
        except FileNotFoundError:
            return None
        if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"Non-ordinary raster location: {item}")
    return path if path.is_file() else None


class RasterGeometry:
    def __init__(self, annotation):
        root = ET.fromstring(annotation)
        if root.findtext(".//adsHeader/polarisation") != "VH":
            raise ValueError("Expected VH annotation for the public measurement")
        self.shape = (int(root.findtext(".//numberOfLines")), int(root.findtext(".//numberOfSamples")))
        records = np.asarray(sorted(
            (int(p.findtext("line")), int(p.findtext("pixel")),
             float(p.findtext("latitude")), float(p.findtext("longitude")))
            for p in root.findall(".//geolocationGridPoint")
        ))
        self.rows = np.unique(records[:, 0])
        self.cols = np.unique(records[:, 1])
        rr, cc = np.meshgrid(self.rows, self.cols, indexing="ij")
        expected = np.column_stack((rr.ravel(), cc.ravel()))
        if (not np.array_equal(records[:, :2], expected)
                or (self.rows[0], self.cols[0]) != (0, 0)
                or (self.rows[-1], self.cols[-1]) != tuple(n - 1 for n in self.shape)):
            raise ValueError("Incomplete rectangular GRD geolocation grid")
        self.latlon = records[:, 2:].reshape(*rr.shape, 2)
        self.initial = LinearNDInterpolator(records[:, 2:], records[:, :2])

    def evaluate(self, rc):
        row = np.clip(np.searchsorted(self.rows, rc[:, 0]) - 1, 0, len(self.rows) - 2)
        col = np.clip(np.searchsorted(self.cols, rc[:, 1]) - 1, 0, len(self.cols) - 2)
        dy, dx = self.rows[row + 1] - self.rows[row], self.cols[col + 1] - self.cols[col]
        y = ((rc[:, 0] - self.rows[row]) / dy)[:, None]
        x = ((rc[:, 1] - self.cols[col]) / dx)[:, None]
        a, b = self.latlon[row, col], self.latlon[row, col + 1]
        c, d = self.latlon[row + 1, col], self.latlon[row + 1, col + 1]
        top, bottom = a + x * (b - a), c + x * (d - c)
        derivative_r = (bottom - top) / dy[:, None]
        derivative_c = ((1 - y) * (b - a) + y * (d - c)) / dx[:, None]
        return top + y * (bottom - top), derivative_r, derivative_c

    def pixel(self, latlon):
        rc = self.initial(latlon)
        usable = np.isfinite(rc).all(axis=1)
        valid = rc[usable]
        wanted = latlon[usable]
        for _ in range(3):
            mapped, dr, dc = self.evaluate(valid)
            jacobian = np.stack((dr, dc), axis=-1)
            valid += np.linalg.solve(jacobian, (wanted - mapped)[..., None])[..., 0]
        mapped, _, _ = self.evaluate(valid)
        valid[np.max(np.abs(mapped - wanted), axis=1) > 1e-7] = np.nan
        rc[usable] = valid
        return rc


class GRD:
    """Read same-sampled local DN power. An empty or unavailable tile yields NaN."""

    def __init__(self, product, measurement_url, annotation_url, zone, local_root, fetch=False,
                 max_network_bytes=BYTE_LIMIT):
        if PRODUCT_ID.fullmatch(product) is None or not 1 <= zone <= 60:
            raise ValueError("Expected a Sentinel-1 product identifier and a northern UTM zone")
        self.measurement = public_asset(measurement_url, product, "measurement/iw-vh.tiff")
        self.annotation = public_asset(annotation_url, product, "annotation/iw-vh.xml")
        self.folder = Path(local_root).absolute() / product
        if "private" in (part.casefold() for part in self.folder.parts):
            raise ValueError("The GRD cache must reside in an ordinary directory")
        self.zone = zone
        self.fetch = fetch
        self.max_network_bytes = max_network_bytes
        if max_network_bytes < 0:
            raise ValueError("The network budget cannot be negative")
        self.network_bytes = 0
        self.local_tiles = 0
        self.network_tiles = 0
        self.network_failures = 0
        self._tiles = OrderedDict()
        self._missing = set()
        xml = self._metadata("vh.xml", self.annotation, ANNOTATION_LIMIT)
        self.geometry = RasterGeometry(xml)
        hdr = self._metadata("tiff_head.bin", self.measurement, HEADER_SIZE, start=0)
        self._tiff = tifffile.TiffFile(BytesIO(hdr))
        self.page = self._tiff.pages[0]
        if (not self.page.is_tiled or tuple(self.page.shape) != self.geometry.shape
                or self.page.dtype != np.dtype("uint16") or self.page.samplesperpixel != 1):
            raise ValueError("VH measurement disagrees with its COG or annotation layout")
        self.height, self.width = self.geometry.shape
        self.tile_height, self.tile_width = self.page.tilelength, self.page.tilewidth
        self.tile_cols = (self.width + self.tile_width - 1) // self.tile_width

    def _request(self, url, limit, start=None):
        remaining = self.max_network_bytes - self.network_bytes
        if not self.fetch or remaining <= 0 or (start is not None and limit > remaining):
            return None
        cap = min(remaining, limit)
        request_headers = {}
        if start is not None:
            end = start + limit - 1
            request_headers["Range"] = f"bytes={start}-{end}"
            url += "?" + urlencode({"range_block": f"{start}-{end}"})
        try:
            with urlopen(Request(url, headers=request_headers), timeout=20) as reply:
                if urlsplit(reply.geturl()).netloc != HOST:
                    raise ValueError("Unexpected public archive redirection")
                if start is not None:
                    if reply.status != 206 or not reply.headers.get("Content-Range", "").startswith(
                        f"bytes {start}-{end}/"
                    ):
                        raise ValueError("Incomplete public COG byte range")
                elif reply.status != 200:
                    raise ValueError("Cannot retrieve public VH annotation")
                declared = int(reply.headers.get("Content-Length", cap))
                if declared < 0 or declared > cap or (start is not None and declared != limit):
                    raise ValueError("Unexpected public archive response length")
                payload = reply.read(declared)
                self.network_bytes += len(payload)
                if len(payload) != declared:
                    raise ValueError("Truncated public archive response")
                return payload
        except (URLError, TimeoutError, OSError, ValueError):
            self.network_failures += 1
            return None

    def _metadata(self, name, url, limit, start=None):
        local = ordinary_file(self.folder / name)
        if local is not None:
            payload = local.read_bytes()
            if not payload or len(payload) > limit or (start is not None and len(payload) != limit):
                raise ValueError(f"Unexpected cached metadata length for {name}")
            return payload
        payload = self._request(url, limit, start)
        if payload is None:
            raise FileNotFoundError(f"Public GRD metadata unavailable: {self.folder.name}/{name}")
        return payload

    def tile(self, index):
        """RAM-only LRU of 3×3-smoothed DN power with the source mask preserved."""
        if index in self._tiles:
            self._tiles.move_to_end(index)
            return self._tiles[index]
        if index in self._missing:
            return None
        start, size = self.page.dataoffsets[index], self.page.databytecounts[index]
        if size <= 0:
            self._missing.add(index)
            return None
        file = ordinary_file(self.folder / f"{index}.deflate")
        if file is None:
            payload = self._request(self.measurement, size, start)
            if payload is None:
                self._missing.add(index)
                return None
            self.network_tiles += 1
        else:
            if file.stat().st_size != size:
                raise ValueError("Invalid cached compressed tile length")
            payload = file.read_bytes()
            self.local_tiles += 1
        raw = self.page.decode(payload, index)[0][0, :, :, 0].astype(np.float32)
        averaged = uniform_filter(raw ** 2, 3, mode="nearest")
        power = 10 * np.log10(np.maximum(averaged, 1))
        power[(raw == 0) | (averaged <= 0)] = np.nan
        self._tiles[index] = power
        if len(self._tiles) > CACHE_LIMIT:
            self._tiles.popitem(last=False)
        return power

    def points(self, east_north):
        """Sample array-shaped northern UTM points after exact bilinear-cell inversion."""
        points = np.asarray(east_north, dtype=float)
        if points.ndim == 0 or points.shape[-1] != 2:
            raise ValueError("Pass a last dimension of [easting, northing]")
        xy = points.reshape(-1, 2)
        result = np.full(len(xy), np.nan, dtype=np.float32)
        real = np.flatnonzero(np.isfinite(xy).all(axis=1))
        rc = self.geometry.pixel(inverse_utm(xy[real], self.zone))
        valid = np.isfinite(rc).all(axis=1)
        rows, cols = np.rint(rc[valid]).astype(int).T
        yy, xx = rows % self.tile_height, cols % self.tile_width
        keep = ((rows >= 3) & (rows < self.height - 3) & (cols >= 3) & (cols < self.width - 3)
                & (yy >= 3) & (yy < self.tile_height - 3) & (xx >= 3) & (xx < self.tile_width - 3))
        indexes = (rows[keep] // self.tile_height) * self.tile_cols + cols[keep] // self.tile_width
        yy, xx = yy[keep], xx[keep]
        out = real[valid][keep]
        order = np.argsort(indexes, kind="stable")
        boundaries = np.r_[0, np.flatnonzero(np.diff(indexes[order])) + 1, len(order)]
        for a, b in zip(boundaries[:-1], boundaries[1:], strict=True):
            use = order[a:b]
            if len(use):
                power = self.tile(int(indexes[use[0]]))
                if power is not None:
                    result[out[use]] = power[yy[use], xx[use]]
        return result.reshape(points.shape[:-1])
