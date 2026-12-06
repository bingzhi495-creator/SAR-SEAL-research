"""Read bounded public JRC MonthlyHistory TIFF blocks for anonymous point samples."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import re
from struct import pack
from threading import Lock

import numpy as np
from PIL import Image
import requests
import tifffile


HOSTS = (
    "https://data.source.coop/epoch/jrc-global-surface-water-monthly/",
    "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GSWE/MonthlyHistory/VER5-0/",
)
WIDTH = 40000
BLOCK = 256
CAP = 28 << 20
HEADER = 262144


def path_for(month, east, north):
    shift_x = (east + 180) * 4000
    shift_y = (80 - north) * 4000
    return f"tiles/2020/2020_{month}/2020_{month}-{shift_y:010d}-{shift_x:010d}.tif"


def decode_lzw(encoded):
    """Decode one 8-bit LZW tile with Pillow's TIFF decoder."""
    tags = ((256, 4, BLOCK), (257, 4, BLOCK), (258, 3, 8), (259, 3, 5),
            (262, 3, 1), (273, 4, 8 + 2 + 9 * 12 + 4), (277, 3, 1),
            (278, 4, BLOCK), (279, 4, len(encoded)))
    entries = b"".join(pack("<HHII", tag, field_type, 1, value) for tag, field_type, value in tags)
    header = b"II" + pack("<HIH", 42, 8, len(tags)) + entries + pack("<I", 0)
    with Image.open(BytesIO(header + encoded)) as tile:
        values = np.array(tile, dtype=np.uint8)
    if values.shape != (BLOCK, BLOCK) or values.max() > 2:
        raise ValueError("Unexpected monthly surface-water tile labels")
    return values


class Monthly:
    def __init__(self):
        self.lock = Lock()
        self.spent = 0
        self.received = 0
        self.transport = Counter()
        self.catalog = {}
        self.decoded = Counter()

    def span(self, path, offset, length):
        if length < 1:
            raise ValueError("Invalid TIFF byte segment")
        end = offset + length - 1
        for base in (*HOSTS, HOSTS[0]):
            with self.lock:
                if self.spent + length > CAP:
                    self.transport["budget_exhausted"] += 1
                    return None
                self.spent += length
            try:
                headers = {"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"}
                with requests.get(base + path, headers=headers, params={"part": f"{offset}-{end}"},
                                  stream=True, timeout=(8, 12), allow_redirects=False) as response:
                    value = response.headers.get("Content-Range", "")
                    if (response.status_code != 206 or
                            not re.fullmatch(fr"bytes {offset}-{end}/[0-9]+", value) or
                            int(response.headers.get("Content-Length", "-1")) != length):
                        with self.lock:
                            self.transport[f"invalid_http_{response.status_code}"] += 1
                        continue
                    body = response.raw.read(length)
                    with self.lock:
                        self.received += len(body)
                        self.transport["http_206_exact" if len(body) == length else "short_read"] += 1
                    if len(body) == length:
                        return body
            except (requests.RequestException, OSError, ValueError) as error:
                with self.lock:
                    self.transport[type(error).__name__] += 1
        return None

    def metadata(self, month, east, north):
        path = path_for(month, east, north)
        if path in self.catalog:
            return self.catalog[path]
        header = self.span(path, 0, HEADER)
        result = None
        if header is not None:
            with tifffile.TiffFile(BytesIO(header)) as raster:
                page = raster.pages[0]
                expected = ((WIDTH, WIDTH), BLOCK, BLOCK, 5, 1, 1, "uint8")
                actual = (page.shape, page.tilelength, page.tilewidth, page.compression,
                          page.predictor, page.fillorder, str(page.dtype))
                if actual != expected or not page.is_tiled:
                    raise ValueError("Unexpected JRC 2020 TIFF encoding")
                if page.tags["ModelTiepointTag"].value != (0., 0., 0., east, north, 0.):
                    raise ValueError("Unexpected JRC raster tile origin")
                if page.tags["ModelPixelScaleTag"].value[:2] != (.00025, .00025):
                    raise ValueError("Unexpected JRC resolution")
                keys = page.tags["GeoKeyDirectoryTag"].value[4:]
                if (2048, 0, 1, 4326) not in tuple(zip(*[iter(keys)] * 4)):
                    raise ValueError("Unexpected JRC coordinate reference")
                count = ((WIDTH + BLOCK - 1) // BLOCK) ** 2
                if len(page.dataoffsets) != count or len(page.databytecounts) != count:
                    raise ValueError("Unexpected JRC tile index length")
                result = path, page.dataoffsets, page.databytecounts
        self.catalog[path] = result
        return result

    def points(self, month, lon, lat):
        xy = np.column_stack((lon.ravel(), lat.ravel()))
        refs = 10 * np.column_stack((np.floor(xy[:, 0] / 10), np.ceil(xy[:, 1] / 10))).astype(int)
        zones, assignment = np.unique(refs, axis=0, return_inverse=True)
        values = np.zeros(len(xy), dtype=np.uint8)
        with ThreadPoolExecutor(max_workers=8) as workers:
            futures = []
            for i, (east, north) in enumerate(zones):
                data = self.metadata(month, east, north)
                if data is None:
                    continue
                path, offsets, lengths = data
                take = np.flatnonzero(assignment == i)
                cr = np.floor((xy[take] - [east, north]) * [4000, -4000]).astype(int)
                # Exact latitude boundaries are assigned to the tile ending at that latitude.
                if (cr < 0).any() or (cr >= WIDTH).any():
                    raise ValueError("Point outside JRC tile")
                cols, rows = cr.T
                tiles = (rows // BLOCK) * ((WIDTH + BLOCK - 1) // BLOCK) + cols // BLOCK
                for block in np.unique(tiles):
                    use = tiles == block
                    job = workers.submit(self.span, path, offsets[block], lengths[block])
                    futures.append((job, take[use], rows[use] % BLOCK, cols[use] % BLOCK))
            for job, take, row, col in futures:
                encoded = job.result()
                if encoded is None:
                    self.decoded["missing"] += 1
                    continue
                values[take] = decode_lzw(encoded)[row, col]
                self.decoded["tiles"] += 1
        return values.reshape(lon.shape)

    def receipt(self):
        return dict(read_bytes=self.received, requested_byte_budget_charged=self.spent,
                    max_byte_budget=CAP, transport=dict(self.transport),
                    tile_readout=dict(self.decoded),
                    verified_headers=sum(meta is not None for meta in self.catalog.values()),
                    unavailable_headers=sum(meta is None for meta in self.catalog.values()))
