"""Recompute the historical optical check without emitting facility coordinates."""

import argparse
from io import RawIOBase, SEEK_CUR, SEEK_END, SEEK_SET
import json
import math
from pathlib import Path

import numpy as np
import requests
import tifffile


STAC = "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/"
PER_RASTER_CAP = 1536 * 1024
TOTAL_SCIENCE_CAP = 4 * 1024**2
RECEIPT = Path(__file__).with_name("measurement.json")


class RangedRaster(RawIOBase):
    def __init__(self, session, url, ledger):
        self.session = session
        self.url = url
        self.ledger = ledger
        self.position = self.bytes = 0
        with session.head(url, timeout=(6, 12)) as response:
            response.raise_for_status()
            self.size = int(response.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=SEEK_SET):
        position = {SEEK_SET: 0, SEEK_CUR: self.position, SEEK_END: self.size}[whence] + offset
        if not 0 <= position <= self.size:
            raise ValueError("Invalid raster offset")
        self.position = position
        return position

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.position + size, self.size)
        needed = end - self.position
        if not needed:
            return b""
        if self.bytes + needed > PER_RASTER_CAP:
            raise ValueError("Raster read would exceed the per-product cap")
        if self.ledger["bytes"] + needed > TOTAL_SCIENCE_CAP:
            raise ValueError("Raster read would exceed the total body cap")
        key = f"{self.position}-{end - 1}"
        headers = {"Range": f"bytes={key}", "Accept-Encoding": "identity"}
        with self.session.get(self.url, params={"scl_range": key}, headers=headers,
                              stream=True, timeout=(8, 20)) as response:
            if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {key}/{self.size}":
                raise ValueError("Raster did not return its expected partial body")
            payload = response.raw.read(needed)
        if len(payload) != needed:
            raise ValueError("Truncated optical object")
        self.position = end
        self.bytes += needed
        self.ledger["bytes"] += needed
        return payload


def utm_31n(longitude, latitude):
    """WGS84 transverse Mercator series for the small region audited here."""
    if not (0 <= longitude < 6 and 0 <= latitude < 10):
        raise ValueError("Manual source points must be in the local EPSG:32631 area")
    longitude, latitude = np.radians([longitude, latitude])
    ecc = 0.0066943799901413165
    major_axis, scale = 6378137.0, 0.9996
    sin_lat, cos_lat, tan_lat = np.sin(latitude), np.cos(latitude), np.tan(latitude)
    tangent2 = tan_lat**2
    e_prime = ecc / (1 - ecc)
    curvature = e_prime * cos_lat**2
    differential = (longitude - np.radians(3.0)) * cos_lat
    vertical_radius = major_axis / np.sqrt(1 - ecc * sin_lat**2)
    meridian = major_axis * (
        (1 - ecc/4 - 3*ecc**2/64 - 5*ecc**3/256) * latitude
        - (3*ecc/8 + 3*ecc**2/32 + 45*ecc**3/1024) * np.sin(2*latitude)
        + (15*ecc**2/256 + 45*ecc**3/1024) * np.sin(4*latitude)
        - 35*ecc**3/3072 * np.sin(6*latitude))
    easting = 500000 + scale * vertical_radius * (
        differential + (1 - tangent2 + curvature) * differential**3/6
        + (5 - 18*tangent2 + tangent2**2 + 72*curvature - 58*e_prime) * differential**5/120)
    northing = scale * (meridian + vertical_radius * tan_lat * (
        differential**2/2
        + (5 - tangent2 + 9*curvature + 4*curvature**2) * differential**4/24
        + (61 - 58*tangent2 + tangent2**2 + 600*curvature - 330*e_prime) * differential**6/720))
    return np.array([easting, northing])


def crop(session, url, origin, ledger):
    with RangedRaster(session, url, ledger) as source, tifffile.TiffFile(source) as tif:
        page = tif.pages[0]
        tags = page.geotiff_tags
        if tags["ProjectedCSTypeGeoKey"] != 32631:
            raise ValueError("Unexpected COG CRS")
        easting, northing = tags["ModelTiepoint"][3:5]
        sx, sy = tags["ModelPixelScale"][:2]
        cx, cy = origin
        x0 = math.floor((cx - 600 - easting) / sx)
        x1 = math.ceil((cx + 600 - easting) / sx)
        y0 = math.floor((northing - cy - 600) / sy)
        y1 = math.ceil((northing - cy + 600) / sy)
        if not (0 <= x0 < x1 <= page.imagewidth and 0 <= y0 < y1 <= page.imagelength):
            raise ValueError("Requested square is outside the optical granule")
        tile_width, tile_height = page.tilewidth, page.tilelength
        tiles_per_row = math.ceil(page.imagewidth / tile_width)
        data = np.zeros((y1 - y0, x1 - x0), dtype=page.dtype)
        for row in range(y0 // tile_height, (y1 - 1) // tile_height + 1):
            for col in range(x0 // tile_width, (x1 - 1) // tile_width + 1):
                number = row * tiles_per_row + col
                source.seek(page.dataoffsets[number])
                block, _, _ = page.decode(source.read(page.databytecounts[number]), number)
                if block is None:
                    raise ValueError("Unexpected empty optical tile")
                tile = block.reshape(tile_height, tile_width)
                left, top = col * tile_width, row * tile_height
                a, b = max(x0, left), min(x1, left + tile_width)
                c, d = max(y0, top), min(y1, top + tile_height)
                data[c-y0:d-y0, a-x0:b-x0] = tile[c-top:d-top, a-left:b-left]
        rows, cols = np.indices(data.shape)
        x = easting + sx * (x0 + cols + 0.5)
        y = northing - sy * (y0 + rows + 0.5)
        return data, x, y, source.bytes


def distance2(x, y, center):
    return (x - center[0])**2 + (y - center[1])**2


def ring(radius2):
    return (radius2 >= 100**2) & (radius2 <= 220**2)


def peak(data, x, y, center):
    radius2 = distance2(x, y, center)
    choose = radius2 <= 60**2
    inner = data[choose].astype(float)
    outer = data[ring(radius2)].astype(float)
    if not len(inner) or not len(outer) or np.any(inner <= 0) or np.any(outer <= 0):
        return None
    background = np.median(outer)
    scale = max(1, 1.4826 * np.median(np.abs(outer - background)))
    maximum = int(np.argmax(inner))
    location = np.array([x[choose][maximum], y[choose][maximum]])
    return (inner[maximum] - background) / scale, location


def inspect(record, origin, ledger):
    directions = np.arange(8) * np.pi / 4
    offsets = np.column_stack((np.cos(directions), np.sin(directions)))
    centers = np.vstack((origin, origin + 350 * offsets))
    with requests.Session() as session:
        session.trust_env = False
        item_url = STAC + record["item"]
        with session.get(item_url, stream=True, timeout=(6, 12)) as response:
            response.raise_for_status()
            raw = response.raw.read(72_001, decode_content=True)
        if len(raw) > 72_000:
            raise ValueError("Optical catalogue result exceeded the metadata cap")
        item = json.loads(raw)
        if item["properties"]["datetime"] != record["utc"]:
            raise ValueError("Optical catalogue time changed")
        assets = item["assets"]
        classes, x, y, qa_bytes = crop(session, assets["scl"]["href"], origin, ledger)
        fractions = [np.mean(classes[ring(distance2(x, y, point))] == 6) for point in centers]
        eligible = [fraction >= .9 for fraction in fractions]
        result = {key: record[key] for key in ("site", "item", "utc")}
        control_count = int(sum(eligible[1:]))
        result.update(scl_body_bytes=qa_bytes, scl_centre_water_fraction=round(float(fractions[0]), 4),
                      eligible_control_count=control_count)
        if not eligible[0] or control_count < 5:
            return result, None
        data, x, y, science_bytes = crop(session, assets["nir"]["href"], origin, ledger)
        scores = [peak(data, x, y, point) if safe else None for point, safe in zip(centers, eligible)]
        controls = [float(value[0]) for value in scores[1:] if value is not None]
        result.update(nir_body_bytes=science_bytes)
        if scores[0] is None or len(controls) < 5:
            return result, None
        value, location = scores[0]
        result.update(centre_peak_standardized=round(float(value), 3),
                      shift_max_standardized=round(max(controls), 3),
                      peak_distance_from_notice_m=round(float(np.linalg.norm(location - origin)), 2))
        return result, location if value >= 8 and value > max(controls) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notice-26", nargs=2, type=float, required=True, metavar=("LON", "LAT"))
    parser.add_argument("--notice-27", nargs=2, type=float, required=True, metavar=("LON", "LAT"))
    args = parser.parse_args()
    origins = {"notice_26": utm_31n(*args.notice_26), "notice_27": utm_31n(*args.notice_27)}
    reference = json.loads(RECEIPT.read_text(encoding="utf-8"))
    ledger = {"bytes": 0}
    supported = {name: [] for name in origins}
    for record in reference["optical"]:
        result, point = inspect(record, origins[record["site"]], ledger)
        print(json.dumps(result))
        if point is not None:
            supported[record["site"]].append(point)
    for name, points in supported.items():
        distances = [round(float(np.linalg.norm(point - previous)), 2)
                     for i, point in enumerate(points) for previous in points[:i]]
        print(json.dumps({"site": name, "supported_dates": len(points), "pairwise_distances_m": distances}))
    print(json.dumps({"optical_raster_body_bytes": ledger["bytes"]}))


if __name__ == "__main__":
    main()

