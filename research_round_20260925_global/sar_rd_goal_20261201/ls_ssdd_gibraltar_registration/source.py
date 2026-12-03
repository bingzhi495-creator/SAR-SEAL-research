"""Read only the fixed VV COG overview and its published geolocation grid."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import re
import runpy
import struct
import zlib
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.interpolate import RegularGridInterpolator
import shapely

HERE = Path(__file__).resolve().parent
SCOPE = runpy.run_path(str(HERE.parent / "ls_ssdd_test_grd_source_geometry/probe.py"))
PRODUCT = SCOPE["IDS"]["15"]
BASE = f'{SCOPE["AWS"]}/GRD/2020/6/16/IW/DV/{PRODUCT}'
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_50m_land.geojson"
LEVEL = 3
TILE = 1024
CAP = 23_000_000


def ifds(header):
    if header[:4] != b"II\x2a\x00":
        raise ValueError("Source is not the accepted little-endian TIFF")
    offset, = struct.unpack_from("<I", header, 4)
    pages = []
    while offset:
        if len(pages) > 12:
            raise ValueError("Broken TIFF directory chain")
        count, = struct.unpack_from("<H", header, offset)
        tags = {t: (typ, n, val) for t, typ, n, val in
                (struct.unpack_from("<HHII", header, offset + 2 + i*12) for i in range(count))}
        pages.append(tags)
        offset, = struct.unpack_from("<I", header, offset + 2 + count*12)
    return pages


def values(header, tags, code):
    fmt, count, location = tags[code]
    if fmt != 4:
        raise ValueError("Expected 32-bit offsets in the registered COG")
    return (location,) if count == 1 else struct.unpack_from(f"<{count}I", header, location)


def overview():
    url = f"{BASE}/measurement/iw-vv.tiff"
    get = SCOPE["s3_range"]
    header, head = get(url, 0, 131_071)
    total = head["object_bytes"]
    pages = ifds(header)
    base, page = pages[0], pages[LEVEL]
    w, h = (page[i][2] for i in (256, 257))
    full_w, full_h = (base[i][2] for i in (256, 257))
    offsets, counts = (values(header, page, i) for i in (324, 325))
    if (w, h, full_w, full_h) != (3209, 2089, 25667, 16705) or len(offsets) != 12:
        raise ValueError("Source overview geometry differs")
    wanted = {258: 16, 259: 8, 317: 1, 322: TILE, 323: TILE}
    if any(page[k][2] != v for k, v in wanted.items()):
        raise ValueError("Tiled overview format differs")
    spend = len(header) + sum(counts)
    if not 0 < spend <= CAP:
        raise ValueError("COG transfer plan crossed its limit")

    def fetch(span):
        o, n = span
        body, _ = get(url, o, o+n-1, total)
        decoder = zlib.decompressobj()
        decoded = decoder.decompress(body, 2 * TILE**2 + 1)
        if len(decoded) != 2*TILE**2 or not decoder.eof or decoder.unused_data:
            raise ValueError("COG tile does not match the fixed uint16 extent")
        return np.frombuffer(decoded, dtype="<u2").reshape(TILE, TILE), sha256(body).hexdigest()

    wide = (w + TILE - 1)//TILE
    tall = (h + TILE - 1)//TILE
    image = np.empty((tall*TILE, wide*TILE), dtype=np.uint16)
    receipts = []
    with ThreadPoolExecutor(6) as pool:
        for i, (arr, checksum) in enumerate(pool.map(fetch, zip(offsets, counts, strict=True))):
            row, col = divmod(i, wide)
            image[row*TILE:(row+1)*TILE, col*TILE:(col+1)*TILE] = arr
            receipts.append(checksum)
    return image[:h, :w].copy(), dict(cog_url=url, total_object_bytes=total, reading_bytes=spend,
        ifd_header_sha256=sha256(header).hexdigest(), overview_page=LEVEL, compressed_tile_sha256=receipts,
        overview_width_height=[w, h], full_width_height=[full_w, full_h])


def geolocation():
    url = f"{BASE}/annotation/iw-vv.xml"
    total = SCOPE["size"](url)
    size = 196_608
    tail, _ = SCOPE["s3_range"](url, total-size, total-1, total)
    block = re.search(rb'<geolocationGridPointList count="(\d+)">(.*?)</geolocationGridPointList>', tail, re.S)
    points = ElementTree.fromstring(b"<p>" + block[2] + b"</p>")
    x = sorted({int(a.findtext("pixel")) for a in points})
    y = sorted({int(a.findtext("line")) for a in points})
    if (len(x), len(y), len(points), int(block[1])) != (21, 10, 210, 210):
        raise ValueError("Official source geolocation grid changed")
    coords = {(int(a.findtext("pixel")), int(a.findtext("line"))):
              [float(a.findtext("longitude")), float(a.findtext("latitude"))] for a in points}
    values = np.array([[coords[c, r] for c in x] for r in y])
    model = RegularGridInterpolator((y, x), values, bounds_error=False)
    return model, dict(annotation_url=url, annotation_bytes=size, annotation_tail_sha256=sha256(tail).hexdigest())


def land_geometry():
    body, receipt = SCOPE["SOURCE"]["bounded"](LAND, 5_000_000)
    if receipt["status"] != 200:
        raise ValueError("Could not acquire the fixed Natural Earth land layer")
    features = json.loads(body)["features"]
    domain = shapely.box(-6.5, 34.7, -2.9, 37.0)
    polygons = [shapely.geometry.shape(f["geometry"]) for f in features]
    terrain = shapely.union_all([a.intersection(domain) for a in polygons if a.intersects(domain)])
    return terrain.buffer(-.006), dict(land_url=LAND, land_bytes=len(body), land_sha256=sha256(body).hexdigest())
